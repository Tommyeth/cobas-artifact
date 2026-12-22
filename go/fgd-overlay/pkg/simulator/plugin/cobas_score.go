package plugin

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	resourcehelper "k8s.io/kubectl/pkg/util/resource"
	"k8s.io/kubernetes/pkg/scheduler/framework"

	simontype "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type"
	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/utils"
)

const cobasCycleStateKey framework.StateKey = "CobasCycleFloatScores"

type cobasCycleScores struct {
	mu     sync.Mutex
	scores map[string]float64
	nodes  map[string]NodeStateInt
	pod    PodSpecInt
	valid  bool
}

func (c *cobasCycleScores) Clone() framework.StateData {
	c.mu.Lock()
	defer c.mu.Unlock()
	cpScores := make(map[string]float64, len(c.scores))
	for k, v := range c.scores {
		cpScores[k] = v
	}
	cpNodes := make(map[string]NodeStateInt, len(c.nodes))
	for k, v := range c.nodes {
		cpNodes[k] = v.Copy()
	}
	return &cobasCycleScores{
		scores: cpScores,
		nodes:  cpNodes,
		pod:    c.pod,
		valid:  c.valid,
	}
}

func extractNodeStateInt(handle framework.Handle, nodeName string) (NodeStateInt, error) {
	nodeResPtr := utils.GetNodeResourceViaHandleAndName(handle, nodeName)
	if nodeResPtr == nil {
		return NodeStateInt{}, fmt.Errorf("failed to get nodeRes(%s)", nodeName)
	}
	nr := *nodeResPtr
	var memCapMib, memLeftMib int64
	if ni, err := handle.SnapshotSharedLister().NodeInfos().Get(nodeName); err == nil && ni != nil && ni.Node() != nil {
		memCapBytes := ni.Node().Status.Allocatable.Memory().Value()
		memUsedBytes := ni.Requested.Memory
		memCapMib = memCapBytes / (1024 * 1024)
		memLeftMib = (memCapBytes - memUsedBytes) / (1024 * 1024)
		if memLeftMib < 0 {
			memLeftMib = 0
		}
	}
	gpuList := make([]int64, len(nr.MilliGpuLeftList))
	copy(gpuList, nr.MilliGpuLeftList)
	return NodeStateInt{
		NodeID:           nodeName,
		GpuModel:         nr.GpuType,
		MilliCpuLeft:     nr.MilliCpuLeft,
		MilliCpuCap:      nr.MilliCpuCapacity,
		MemMibLeft:       memLeftMib,
		MemMibCap:        memCapMib,
		MilliGpuLeftList: gpuList,
	}, nil
}

func extractPodSpecInt(p *v1.Pod) PodSpecInt {
	pr := utils.GetPodResource(p)
	req, _ := resourcehelper.PodRequestsAndLimits(p)
	memQty := req[v1.ResourceMemory]
	memMib := memQty.Value() / (1024 * 1024)
	var qos string
	var hasQoS bool
	if p.Annotations != nil {
		if q, ok := p.Annotations["openb/qos"]; ok && q != "" {
			qos = q
			hasQoS = true
		}
	}
	return PodSpecInt{
		PodName:  p.Name,
		NumGpu:   int64(pr.GpuNumber),
		MilliGpu: pr.MilliGpu,
		GpuSpec:  pr.GpuType,
		MilliCpu: pr.MilliCpu,
		MemMib:   memMib,
		QoS:      qos,
		HasQoS:   hasQoS,
	}
}

func currentScoreCfgAndProbes(typicalPods *simontype.TargetPodList) (CobasScoreConfig, []ProbeAtomInt) {
	extCfg, pm, arrIdx := GetActiveCobasRuntime()
	cfg := DefaultCobasSimExtensionConfig().CobasScore
	if extCfg != nil {
		cfg = extCfg.CobasScore
	}
	var probes []ProbeAtomInt
	if pm != nil {
		probes = pm.GetProbesForDecision(arrIdx)
	} else if typicalPods != nil {
		probes = TargetPodListToProbes(*typicalPods)
	}
	return cfg, probes
}

func rankFloatScoresToK8s(floatScores map[string]float64, tieAtol float64, scores framework.NodeScoreList) {
	if len(scores) == 0 {
		return
	}
	if tieAtol <= 0 {
		tieAtol = 1e-12
	}
	vMax := math.Inf(-1)
	for _, ns := range scores {
		if sc, ok := floatScores[ns.Name]; ok && sc > vMax {
			vMax = sc
		}
	}
	if math.IsInf(vMax, -1) {
		for i := range scores {
			scores[i].Score = framework.MinNodeScore
		}
		return
	}

	tol := tieAtol * math.Max(1.0, math.Abs(vMax))
	var tiedWinners []string
	for _, ns := range scores {
		if sc, ok := floatScores[ns.Name]; ok && (vMax-sc) <= tol {
			tiedWinners = append(tiedWinners, ns.Name)
		}
	}
	sort.Strings(tiedWinners)
	uniqueWinner := ""
	if len(tiedWinners) > 0 {
		uniqueWinner = tiedWinners[0]
	}

	// Sort remaining nodes deterministically to map smoothly onto [0, 99]
	type entry struct {
		idx  int
		name string
		sc   float64
		ok   bool
	}
	entries := make([]entry, len(scores))
	for i, ns := range scores {
		sc, ok := floatScores[ns.Name]
		entries[i] = entry{idx: i, name: ns.Name, sc: sc, ok: ok}
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].ok != entries[j].ok {
			return entries[i].ok
		}
		if math.Abs(entries[i].sc-entries[j].sc) > tol {
			return entries[i].sc > entries[j].sc
		}
		return entries[i].name < entries[j].name
	})

	n := len(entries)
	for rank, e := range entries {
		if !e.ok {
			scores[e.idx].Score = framework.MinNodeScore
		} else if e.name == uniqueWinner {
			scores[e.idx].Score = framework.MaxNodeScore // unique 100!
		} else if n <= 1 {
			scores[e.idx].Score = framework.MaxNodeScore - 1
		} else {
			mapped := int64(99 * (n - 1 - rank) / (n - 1))
			if mapped >= framework.MaxNodeScore {
				mapped = framework.MaxNodeScore - 1
			}
			if mapped < framework.MinNodeScore {
				mapped = framework.MinNodeScore
			}
			scores[e.idx].Score = mapped
		}
	}
}

// ============================================================================
// 1. CoBASScorePlugin
// ============================================================================

type CoBASScorePlugin struct {
	handle      framework.Handle
	typicalPods *simontype.TargetPodList
}

var _ framework.PreScorePlugin = &CoBASScorePlugin{}
var _ framework.ScorePlugin = &CoBASScorePlugin{}
var _ framework.ScoreExtensions = &CoBASScorePlugin{}

func NewCoBASScorePlugin(_ runtime.Object, handle framework.Handle, typicalPods *simontype.TargetPodList) (framework.Plugin, error) {
	p := &CoBASScorePlugin{
		handle:      handle,
		typicalPods: typicalPods,
	}
	allocateGpuIdFunc[p.Name()] = allocateGpuIdBasedOnCoBASScore
	return p, nil
}

func (plugin *CoBASScorePlugin) Name() string {
	return CobasScorePluginName
}

func (plugin *CoBASScorePlugin) PreScore(ctx context.Context, state *framework.CycleState, pod *v1.Pod, nodes []*v1.Node) *framework.Status {
	state.Write(cobasCycleStateKey, &cobasCycleScores{
		scores: make(map[string]float64, len(nodes)),
		nodes:  make(map[string]NodeStateInt, len(nodes)),
		pod:    extractPodSpecInt(pod),
		valid:  true,
	})
	return framework.NewStatus(framework.Success)
}

func (plugin *CoBASScorePlugin) Score(ctx context.Context, state *framework.CycleState, p *v1.Pod, nodeName string) (int64, *framework.Status) {
	if podReq, _ := resourcehelper.PodRequestsAndLimits(p); len(podReq) == 0 {
		return framework.MaxNodeScore, framework.NewStatus(framework.Success)
	}
	ns, err := extractNodeStateInt(plugin.handle, nodeName)
	if err != nil {
		return framework.MinNodeScore, framework.NewStatus(framework.Error, err.Error())
	}
	ps := extractPodSpecInt(p)
	cfg, probes := currentScoreCfgAndProbes(plugin.typicalPods)
	_, _, dphi, ok := SelectGpuSlots(ns, ps, probes, cfg)
	if !ok {
		return framework.MinNodeScore, framework.NewStatus(framework.Success)
	}
	eta := cfg.Eta
	if eta == 0 {
		eta = 1.0
	}
	val := ps.TotalGpuEquiv() + eta*dphi

	if raw, err := state.Read(cobasCycleStateKey); err == nil {
		if cs, ok2 := raw.(*cobasCycleScores); ok2 {
			cs.mu.Lock()
			cs.scores[nodeName] = val
			if cfg.RolloutTopK > 0 {
				cs.nodes[nodeName] = ns
			}
			cs.mu.Unlock()
		}
	}
	return 50, framework.NewStatus(framework.Success)
}

func (plugin *CoBASScorePlugin) ScoreExtensions() framework.ScoreExtensions {
	return plugin
}

func (plugin *CoBASScorePlugin) NormalizeScore(ctx context.Context, state *framework.CycleState, p *v1.Pod, scores framework.NodeScoreList) *framework.Status {
	raw, err := state.Read(cobasCycleStateKey)
	if err != nil {
		return framework.NewStatus(framework.Success)
	}
	cs, ok := raw.(*cobasCycleScores)
	if !ok || !cs.valid {
		return framework.NewStatus(framework.Success)
	}
	cfg, probes := currentScoreCfgAndProbes(plugin.typicalPods)
	floatMap := cs.scores
	if cfg.RolloutTopK > 0 && len(cs.nodes) > 0 {
		nodeSlice := make([]NodeStateInt, 0, len(cs.nodes))
		for _, n := range cs.nodes {
			nodeSlice = append(nodeSlice, n)
		}
		evalScores, _, _, _ := EvaluateCobasPlacement(nodeSlice, cs.pod, probes, cfg)
		floatMap = evalScores
	}
	rankFloatScoresToK8s(floatMap, cfg.TieAtol, scores)
	return framework.NewStatus(framework.Success)
}

func safeFallbackAllocateGpuId(nodeRes simontype.NodeResource, podRes simontype.PodResource) string {
	if podRes.GpuNumber <= 0 {
		return ""
	}
	if podRes.GpuNumber == 1 {
		bestIdx := -1
		var bestLeft int64 = math.MaxInt64
		for i, left := range nodeRes.MilliGpuLeftList {
			if left >= podRes.MilliGpu && left < bestLeft {
				bestLeft = left
				bestIdx = i
			}
		}
		if bestIdx >= 0 {
			return fmt.Sprintf("%d", bestIdx)
		}
		return ""
	}
	type cardAvail struct {
		idx  int
		left int64
	}
	cards := make([]cardAvail, 0, len(nodeRes.MilliGpuLeftList))
	for i, left := range nodeRes.MilliGpuLeftList {
		if left >= podRes.MilliGpu {
			cards = append(cards, cardAvail{idx: i, left: left})
		}
	}
	if len(cards) < podRes.GpuNumber {
		return ""
	}
	sort.Slice(cards, func(a, b int) bool {
		if cards[a].left != cards[b].left {
			return cards[a].left > cards[b].left
		}
		return cards[a].idx < cards[b].idx
	})
	parts := make([]string, podRes.GpuNumber)
	for k := 0; k < podRes.GpuNumber; k++ {
		parts[k] = fmt.Sprintf("%d", cards[k].idx)
	}
	return strings.Join(parts, ",")
}

func allocateGpuIdBasedOnCoBASScore(nodeRes simontype.NodeResource, podRes simontype.PodResource, _ simontype.GpuPluginCfg, typicalPods *simontype.TargetPodList) (gpuId string) {
	cfg, probes := currentScoreCfgAndProbes(typicalPods)
	gpuList := make([]int64, len(nodeRes.MilliGpuLeftList))
	copy(gpuList, nodeRes.MilliGpuLeftList)
	ns := NodeStateInt{
		NodeID:           nodeRes.NodeName,
		GpuModel:         nodeRes.GpuType,
		MilliCpuLeft:     nodeRes.MilliCpuLeft,
		MilliCpuCap:      nodeRes.MilliCpuCapacity,
		MilliGpuLeftList: gpuList,
	}
	ps := PodSpecInt{
		NumGpu:   int64(podRes.GpuNumber),
		MilliGpu: podRes.MilliGpu,
		GpuSpec:  podRes.GpuType,
		MilliCpu: podRes.MilliCpu,
	}
	gid, _, _, ok := SelectGpuSlots(ns, ps, probes, cfg)
	if !ok {
		return safeFallbackAllocateGpuId(nodeRes, podRes)
	}
	return gid
}

// ============================================================================
// 2. SynergyPropScorePlugin (B-SYN / S16)
// ============================================================================

type SynergyPropScorePlugin struct {
	handle      framework.Handle
	typicalPods *simontype.TargetPodList
}

var _ framework.PreScorePlugin = &SynergyPropScorePlugin{}
var _ framework.ScorePlugin = &SynergyPropScorePlugin{}
var _ framework.ScoreExtensions = &SynergyPropScorePlugin{}

func NewSynergyPropScorePlugin(_ runtime.Object, handle framework.Handle, typicalPods *simontype.TargetPodList) (framework.Plugin, error) {
	p := &SynergyPropScorePlugin{handle: handle, typicalPods: typicalPods}
	allocateGpuIdFunc[p.Name()] = allocateGpuIdBasedOnCoBASScore
	return p, nil
}

func (plugin *SynergyPropScorePlugin) Name() string { return SynergyPropScorePluginName }

func (plugin *SynergyPropScorePlugin) PreScore(ctx context.Context, state *framework.CycleState, pod *v1.Pod, nodes []*v1.Node) *framework.Status {
	state.Write(cobasCycleStateKey, &cobasCycleScores{
		scores: make(map[string]float64, len(nodes)),
		pod:    extractPodSpecInt(pod),
		valid:  true,
	})
	return framework.NewStatus(framework.Success)
}

func (plugin *SynergyPropScorePlugin) Score(ctx context.Context, state *framework.CycleState, p *v1.Pod, nodeName string) (int64, *framework.Status) {
	ns, err := extractNodeStateInt(plugin.handle, nodeName)
	if err != nil {
		return framework.MinNodeScore, framework.NewStatus(framework.Error, err.Error())
	}
	val, _, ok := ComputeSynergyPropScore(ns, extractPodSpecInt(p))
	if !ok {
		return framework.MinNodeScore, framework.NewStatus(framework.Success)
	}
	if raw, err := state.Read(cobasCycleStateKey); err == nil {
		if cs, ok2 := raw.(*cobasCycleScores); ok2 {
			cs.mu.Lock()
			cs.scores[nodeName] = val
			cs.mu.Unlock()
		}
	}
	return 50, framework.NewStatus(framework.Success)
}

func (plugin *SynergyPropScorePlugin) ScoreExtensions() framework.ScoreExtensions { return plugin }

func (plugin *SynergyPropScorePlugin) NormalizeScore(ctx context.Context, state *framework.CycleState, p *v1.Pod, scores framework.NodeScoreList) *framework.Status {
	if raw, err := state.Read(cobasCycleStateKey); err == nil {
		if cs, ok := raw.(*cobasCycleScores); ok && cs.valid {
			rankFloatScoresToK8s(cs.scores, 1e-12, scores)
		}
	}
	return framework.NewStatus(framework.Success)
}

// ============================================================================
// 3. TetrisMemScorePlugin (B-TET / S17)
// ============================================================================

type TetrisMemScorePlugin struct {
	handle      framework.Handle
	typicalPods *simontype.TargetPodList
}

var _ framework.PreScorePlugin = &TetrisMemScorePlugin{}
var _ framework.ScorePlugin = &TetrisMemScorePlugin{}
var _ framework.ScoreExtensions = &TetrisMemScorePlugin{}

func NewTetrisMemScorePlugin(_ runtime.Object, handle framework.Handle, typicalPods *simontype.TargetPodList) (framework.Plugin, error) {
	p := &TetrisMemScorePlugin{handle: handle, typicalPods: typicalPods}
	allocateGpuIdFunc[p.Name()] = allocateGpuIdBasedOnCoBASScore
	return p, nil
}

func (plugin *TetrisMemScorePlugin) Name() string { return TetrisMemScorePluginName }

func (plugin *TetrisMemScorePlugin) PreScore(ctx context.Context, state *framework.CycleState, pod *v1.Pod, nodes []*v1.Node) *framework.Status {
	state.Write(cobasCycleStateKey, &cobasCycleScores{
		scores: make(map[string]float64, len(nodes)),
		pod:    extractPodSpecInt(pod),
		valid:  true,
	})
	return framework.NewStatus(framework.Success)
}

func (plugin *TetrisMemScorePlugin) Score(ctx context.Context, state *framework.CycleState, p *v1.Pod, nodeName string) (int64, *framework.Status) {
	ns, err := extractNodeStateInt(plugin.handle, nodeName)
	if err != nil {
		return framework.MinNodeScore, framework.NewStatus(framework.Error, err.Error())
	}
	val, _, ok := ComputeTetrisMemScore(ns, extractPodSpecInt(p))
	if !ok {
		return framework.MinNodeScore, framework.NewStatus(framework.Success)
	}
	if raw, err := state.Read(cobasCycleStateKey); err == nil {
		if cs, ok2 := raw.(*cobasCycleScores); ok2 {
			cs.mu.Lock()
			cs.scores[nodeName] = val
			cs.mu.Unlock()
		}
	}
	return 50, framework.NewStatus(framework.Success)
}

func (plugin *TetrisMemScorePlugin) ScoreExtensions() framework.ScoreExtensions { return plugin }

func (plugin *TetrisMemScorePlugin) NormalizeScore(ctx context.Context, state *framework.CycleState, p *v1.Pod, scores framework.NodeScoreList) *framework.Status {
	if raw, err := state.Read(cobasCycleStateKey); err == nil {
		if cs, ok := raw.(*cobasCycleScores); ok && cs.valid {
			rankFloatScoresToK8s(cs.scores, 1e-12, scores)
		}
	}
	return framework.NewStatus(framework.Success)
}
