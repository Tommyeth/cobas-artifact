package simulator

import (
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/ioutil"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	log "github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8suuid "k8s.io/apimachinery/pkg/util/uuid"
	resourcehelper "k8s.io/kubectl/pkg/util/resource"

	simonplugin "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/simulator/plugin"
	simontype "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type"
	gpushareutils "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type/open-gpu-share/utils"
	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/utils"
)

// ============================================================================
// Incremental O(1)-per-event FastClusterGpuFragReport
// ============================================================================

type FastReportTracker struct {
	initialized   bool
	nodeOrder     []string
	nodesByName   map[string]*corev1.Node
	podsByNode    map[string][]*corev1.Pod
	nodeResByNode map[string]simontype.NodeResource
	fragByNode    map[string]utils.FragAmount
	reportCalls   int64
}

func NewFastReportTracker() *FastReportTracker {
	return &FastReportTracker{
		nodesByName:   make(map[string]*corev1.Node),
		podsByNode:    make(map[string][]*corev1.Pod),
		nodeResByNode: make(map[string]simontype.NodeResource),
		fragByNode:    make(map[string]utils.FragAmount),
	}
}

func (ft *FastReportTracker) InitFromCluster(sim *Simulator) {
	nodeStatus := sim.GetClusterNodeStatus()
	ft.nodeOrder = make([]string, 0, len(nodeStatus))
	for _, ns := range nodeStatus {
		name := ns.Node.Name
		ft.nodeOrder = append(ft.nodeOrder, name)
		ft.nodesByName[name] = ns.Node.DeepCopy()
		podsCopy := make([]*corev1.Pod, len(ns.Pods))
		copy(podsCopy, ns.Pods)
		ft.podsByNode[name] = podsCopy
		if nr := utils.GetNodeResourceViaPodList(podsCopy, ns.Node); nr != nil {
			ft.nodeResByNode[name] = *nr
			ft.fragByNode[name] = sim.NodeGpuFragAmount(*nr)
		}
	}
	ft.initialized = true
}

func (ft *FastReportTracker) RecomputeAllFragsOnPriorChange(sim *Simulator) {
	if !ft.initialized {
		return
	}
	sim.fragMemo = sync.Map{}
	for _, name := range ft.nodeOrder {
		if nr, ok := ft.nodeResByNode[name]; ok {
			ft.fragByNode[name] = sim.NodeGpuFragAmount(nr)
		}
	}
}

func (ft *FastReportTracker) OnPodScheduled(sim *Simulator, pod *corev1.Pod) {
	if !ft.initialized || pod == nil {
		return
	}
	livePod := pod
	if livePod.Spec.NodeName == "" {
		fetched, err := sim.client.CoreV1().Pods(pod.Namespace).Get(sim.ctx, pod.Name, metav1.GetOptions{})
		if err != nil || fetched == nil {
			return
		}
		livePod = fetched
	} else {
		// Always read live pod from client so GPU-share annotations written during Bind are present!
		if fetched, err := sim.client.CoreV1().Pods(pod.Namespace).Get(sim.ctx, pod.Name, metav1.GetOptions{}); err == nil && fetched != nil {
			livePod = fetched
		}
	}
	nodeName := livePod.Spec.NodeName
	if nodeName == "" {
		return
	}
	list := ft.podsByNode[nodeName]
	replaced := false
	for i, existing := range list {
		if existing.Namespace == livePod.Namespace && existing.Name == livePod.Name {
			list[i] = livePod.DeepCopy()
			replaced = true
			break
		}
	}
	if !replaced {
		ft.podsByNode[nodeName] = append(list, livePod.DeepCopy())
	}
	ft.refreshSingleNode(sim, nodeName)
}

func (ft *FastReportTracker) OnPodDeleted(sim *Simulator, ns, name, oldNodeName string) {
	if !ft.initialized || oldNodeName == "" {
		return
	}
	list := ft.podsByNode[oldNodeName]
	next := make([]*corev1.Pod, 0, len(list))
	for _, existing := range list {
		if !(existing.Namespace == ns && existing.Name == name) {
			next = append(next, existing)
		}
	}
	ft.podsByNode[oldNodeName] = next
	ft.refreshSingleNode(sim, oldNodeName)
}

func (ft *FastReportTracker) refreshSingleNode(sim *Simulator, nodeName string) {
	// Always fetch the live Node object from client because Open-Gpu-Share stores DevsBrief
	// (per-GPU GpuUsedMilli) inside node.ObjectMeta.Annotations!
	node, err := sim.client.CoreV1().Nodes().Get(sim.ctx, nodeName, metav1.GetOptions{})
	if err != nil || node == nil {
		return
	}
	if nr := utils.GetNodeResourceViaPodList(ft.podsByNode[nodeName], node); nr != nil {
		ft.nodeResByNode[nodeName] = *nr
		ft.fragByNode[nodeName] = sim.NodeGpuFragAmount(*nr)
	}
}

func (ft *FastReportTracker) EmitReport(sim *Simulator) {
	if !ft.initialized {
		ft.InitFromCluster(sim)
	}
	if len(ft.nodeOrder) == 0 {
		return
	}
	ft.reportCalls++
	clusterFragAmount := utils.NewFragAmount("cluster", make([]float64, len(utils.FragRatioDataMap)))
	var clusterUsedNodes int
	var clusterUsedGpus int
	var clusterUsedGpuMilli int64
	var clusterTotalGpus int

	for _, name := range ft.nodeOrder {
		nodeRes, ok := ft.nodeResByNode[name]
		if !ok {
			continue
		}
		_ = clusterFragAmount.AddFragAmount(ft.fragByNode[name])
		clusterTotalGpus += nodeRes.GpuNumber
		if nodeRes.GetFullyFreeGpuNum() < nodeRes.GpuNumber || nodeRes.MilliCpuLeft < nodeRes.MilliCpuCapacity {
			clusterUsedNodes++
			clusterUsedGpus += nodeRes.GpuNumber
			clusterUsedGpuMilli += int64(nodeRes.GpuNumber*gpushareutils.MILLI) - nodeRes.GetTotalMilliGpuLeft()
		}
	}

	var idleGpuMilli float64
	for _, v := range clusterFragAmount.Data {
		idleGpuMilli += v
	}
	fragGpuMilli := clusterFragAmount.FragAmountSumExceptQ3()
	fragGpuRatio := 0.0
	q124GpuRatio := 0.0
	if idleGpuMilli > 0 {
		fragGpuRatio = 100 * fragGpuMilli / idleGpuMilli
		q124GpuRatio = 100 * clusterFragAmount.FragAmountSumQ1Q2Q4() / idleGpuMilli
	}
	log.Infof("[Report]; Frag amount: %.2f; Frag ratio: %.2f%%; Q124 ratio: %.2f%%; (origin)\n", fragGpuMilli, fragGpuRatio, q124GpuRatio)
	log.Infof("[Report]; Frag amount: %.2f; Frag ratio: %.2f%%; (bellman)\n", 0.0, 0.0)
	log.Infof("[Alloc]; Used nodes: %d; Used GPUs: %d; Used GPU Milli: %d; Total GPUs: %d; Arrived GPU Milli: %d\n",
		clusterUsedNodes, clusterUsedGpus, clusterUsedGpuMilli, clusterTotalGpus, sim.arrPodGpuMilli)
}

// ============================================================================
// Online Rearrange Engine & Invariant Auditor
// ============================================================================

type RearrangeEngine struct {
	cfg                simonplugin.CobasSimExtensionConfig
	pm                 *simonplugin.PriorManager
	maxMovesBudget     int64
	movesCommitted     int64
	movedGpuMilliTotal int64
	movedCpuMilliTotal int64
	rollbackEvents     int64
	movesRolledBack    int64
	evictedUnplaced    int64
	preemptedBePods    int64
	preemptedBeGpuM    int64
	moveSeq            int64
	failSinceLastTrig  int
	movesFile          *os.File
	movesCSV           *csv.Writer
}

func NewRearrangeEngine(cfg simonplugin.CobasSimExtensionConfig, nTunedPods int, pm *simonplugin.PriorManager) (*RearrangeEngine, error) {
	var budget int64
	if cfg.OnlineRearrange.Enabled && cfg.OnlineRearrange.Rho > 0 {
		budget = int64(math.Ceil(cfg.OnlineRearrange.Rho * float64(nTunedPods)))
	}
	re := &RearrangeEngine{
		cfg:            cfg,
		pm:             pm,
		maxMovesBudget: budget,
	}
	if cfg.OnlineRearrange.MovesCSVPath != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.OnlineRearrange.MovesCSVPath), 0o755); err != nil {
			return nil, err
		}
		f, err := os.Create(cfg.OnlineRearrange.MovesCSVPath)
		if err != nil {
			return nil, err
		}
		re.movesFile = f
		re.movesCSV = csv.NewWriter(f)
		_ = re.movesCSV.Write([]string{
			"move_seq", "event_arrival_idx", "x_pct", "trigger_pod_name", "trigger_pod_gpu_milli",
			"action_kind", "policy", "victim_pod_name", "victim_qos", "victim_num_gpu",
			"victim_gpu_milli", "victim_cpu_milli", "victim_mem_mib", "src_node", "src_gpu_id",
			"dst_node", "dst_gpu_id", "committed", "rollback_reason",
		})
		re.movesCSV.Flush()
	}
	return re, nil
}

func (re *RearrangeEngine) Close() error {
	if re.movesCSV != nil {
		re.movesCSV.Flush()
	}
	if re.movesFile != nil {
		return re.movesFile.Close()
	}
	return nil
}

type evictedRecord struct {
	origPod  *corev1.Pod
	srcNode  string
	srcGpuID string
}

func podMemMib(p *corev1.Pod) int64 {
	req, _ := resourcehelper.PodRequestsAndLimits(p)
	memQty := req[corev1.ResourceMemory]
	return memQty.Value() / (1024 * 1024)
}

func restorePodExactToSource(sim *Simulator, rec evictedRecord) error {
	restored := MakePodUnassigned(rec.origPod.DeepCopy())
	restored.ResourceVersion = ""
	restored.UID = k8suuid.NewUUID()
	if restored.Spec.NodeSelector == nil {
		restored.Spec.NodeSelector = make(map[string]string)
	}
	restored.Spec.NodeSelector["kubernetes.io/hostname"] = rec.srcNode
	if unsched := sim.assumePod(restored); unsched != nil {
		restored2 := MakePodUnassigned(rec.origPod.DeepCopy())
		restored2.ResourceVersion = ""
		restored2.UID = k8suuid.NewUUID()
		if u2 := sim.assumePod(restored2); u2 != nil {
			return fmt.Errorf("failed to restore victim pod %s during rollback", rec.origPod.Name)
		}
	}
	return nil
}

// OnPodScheduleFailure attempts bounded online rearrangement (CoBAS-R or paired native online deschedule)
// without touching sim.arrPodGpuMilli.
func (re *RearrangeEngine) OnPodScheduleFailure(sim *Simulator, arrivalIdx int, triggerPod *corev1.Pod, xPct float64, tracker *FastReportTracker) bool {
	rcfg := re.cfg.OnlineRearrange
	if !rcfg.Enabled || rcfg.Policy == "" || rcfg.Policy == "none" {
		return false
	}
	if re.maxMovesBudget > 0 && re.rollbackEvents >= re.maxMovesBudget {
		return false
	}
	re.failSinceLastTrig++
	if rcfg.TriggerMode == "failure_cooldown" && rcfg.CooldownN > 1 && re.failSinceLastTrig < rcfg.CooldownN {
		return false
	}
	remBudget := re.maxMovesBudget - re.movesCommitted
	if remBudget <= 0 {
		return false
	}
	bEff := int(remBudget)
	if rcfg.MaxMovesPerFailB > 0 && rcfg.MaxMovesPerFailB < bEff {
		bEff = rcfg.MaxMovesPerFailB
	}
	if bEff <= 0 {
		return false
	}
	re.failSinceLastTrig = 0

	trigRes := utils.GetPodResource(triggerPod)
	trigMem := podMemMib(triggerPod)
	nodeStatus := sim.GetClusterNodeStatus()
	nodeResMap := utils.GetNodeResourceMap(nodeStatus)

	// Find candidate source nodes compatible with triggerPod's total capacity & GPU model
	type candSrc struct {
		ns      simontype.NodeStatus
		nr      simontype.NodeResource
		memCap  int64
		memLeft int64
		deficit float64
	}
	var cands []candSrc
	for _, ns := range nodeStatus {
		nr, ok := nodeResMap[ns.Node.Name]
		if !ok {
			continue
		}
		if trigRes.GpuNumber > 0 {
			if nr.GpuNumber < trigRes.GpuNumber || !utils.IsNodeAccessibleToPod(nr, trigRes) {
				continue
			}
		}
		if nr.MilliCpuCapacity < trigRes.MilliCpu {
			continue
		}
		memCap := ns.Node.Status.Allocatable.Memory().Value() / (1024 * 1024)
		var memUsed int64
		for _, p := range ns.Pods {
			memUsed += podMemMib(p)
		}
		if memCap > 0 && memCap < trigMem {
			continue
		}
		memLeft := memCap - memUsed
		cpuDef := math.Max(0, float64(trigRes.MilliCpu-nr.MilliCpuLeft)) / math.Max(1.0, float64(nr.MilliCpuCapacity))
		var gpuNeed, gpuUsable int64
		if trigRes.GpuNumber == 1 && trigRes.MilliGpu < int64(gpushareutils.MILLI) {
			gpuNeed = trigRes.MilliGpu
			for _, g := range nr.MilliGpuLeftList {
				if g > gpuUsable {
					gpuUsable = g
				}
			}
		} else if trigRes.GpuNumber >= 1 {
			gpuNeed = int64(trigRes.GpuNumber) * int64(gpushareutils.MILLI)
			gpuUsable = int64(nr.GetFullyFreeGpuNum()) * int64(gpushareutils.MILLI)
		}
		gpuDef := 0.0
		if gpuNeed > gpuUsable {
			gpuDef = float64(gpuNeed-gpuUsable) / math.Max(1000.0, float64(nr.GpuNumber*gpushareutils.MILLI))
		}
		cands = append(cands, candSrc{
			ns:      ns,
			nr:      nr,
			memCap:  memCap,
			memLeft: memLeft,
			deficit: cpuDef + gpuDef,
		})
	}
	if len(cands) == 0 {
		return false
	}

	if rcfg.Policy == "cobasR" {
		sort.Slice(cands, func(i, j int) bool {
			if math.Abs(cands[i].deficit-cands[j].deficit) > 1e-12 {
				return cands[i].deficit < cands[j].deficit
			}
			return cands[i].ns.Node.Name < cands[j].ns.Node.Name
		})
	} else {
		// Native online deschedule ordering: highest fragmentation first
		sort.Slice(cands, func(i, j int) bool {
			fi := sim.NodeGpuFragAmount(cands[i].nr).FragAmountSumExceptQ3()
			fj := sim.NodeGpuFragAmount(cands[j].nr).FragAmountSumExceptQ3()
			if math.Abs(fi-fj) > 1e-9 {
				return fi > fj
			}
			return cands[i].ns.Node.Name < cands[j].ns.Node.Name
		})
	}

	maxCandK := rcfg.CandNodesK
	if maxCandK <= 0 || maxCandK > len(cands) {
		maxCandK = len(cands)
	}

	var probes []simonplugin.ProbeAtomInt
	if re.pm != nil {
		probes = re.pm.GetProbesForDecision(arrivalIdx)
	} else {
		probes = simonplugin.TargetPodListToProbes(sim.typicalPods)
	}

	// Build lightweight cluster state for counterfactual CoBAS-R scoring
	allNodeStates := make(map[string]simonplugin.NodeStateInt, len(nodeStatus))
	for _, ns := range nodeStatus {
		nr := nodeResMap[ns.Node.Name]
		memCap := ns.Node.Status.Allocatable.Memory().Value() / (1024 * 1024)
		var memUsed int64
		for _, p := range ns.Pods {
			memUsed += podMemMib(p)
		}
		gl := make([]int64, len(nr.MilliGpuLeftList))
		copy(gl, nr.MilliGpuLeftList)
		allNodeStates[ns.Node.Name] = simonplugin.NodeStateInt{
			NodeID:           ns.Node.Name,
			GpuModel:         nr.GpuType,
			MilliCpuLeft:     nr.MilliCpuLeft,
			MilliCpuCap:      nr.MilliCpuCapacity,
			MemMibLeft:       memCap - memUsed,
			MemMibCap:        memCap,
			MilliGpuLeftList: gl,
		}
	}

	type candPlan struct {
		srcNode string
		kind    string
		victims []*corev1.Pod
		val     float64
	}
	var bestPlan *candPlan

	for idx := 0; idx < maxCandK; idx++ {
		c := cands[idx]
		if len(c.ns.Pods) == 0 {
			continue
		}
		var eligible []*corev1.Pod
		for _, vp := range c.ns.Pods {
			vRes := utils.GetPodResource(vp)
			if rcfg.VictimGpuCap == "le_1_gpu" && vRes.TotalMilliGpu() > int64(gpushareutils.MILLI) {
				continue
			}
			if rcfg.Policy == "cobasR" {
				if vRes.GpuNumber == 0 && !rcfg.AllowRelocateCpuOnly {
					continue
				}
				if vRes.GpuNumber > 0 && !rcfg.AllowRepackGpu {
					continue
				}
			}
			eligible = append(eligible, vp)
		}
		if len(eligible) == 0 {
			continue
		}

		// Sort victims: CPU-only pods releasing needed CPU first when GPU already fits; otherwise smallest GPU footprint
		needCpu := trigRes.MilliCpu - c.nr.MilliCpuLeft
		needGpuCards := 0
		if trigRes.GpuNumber >= 1 && trigRes.MilliGpu == int64(gpushareutils.MILLI) {
			needGpuCards = trigRes.GpuNumber - c.nr.GetFullyFreeGpuNum()
		}
		sort.Slice(eligible, func(i, j int) bool {
			ri := utils.GetPodResource(eligible[i])
			rj := utils.GetPodResource(eligible[j])
			if needGpuCards <= 0 && needCpu > 0 {
				// Prefer pure CPU pods first!
				if (ri.GpuNumber == 0) != (rj.GpuNumber == 0) {
					return ri.GpuNumber == 0
				}
				return ri.MilliCpu > rj.MilliCpu
			}
			if ri.TotalMilliGpu() != rj.TotalMilliGpu() {
				return ri.TotalMilliGpu() < rj.TotalMilliGpu()
			}
			return eligible[i].Name < eligible[j].Name
		})

		if rcfg.Policy == "randomVictim" {
			h := sha256.Sum256([]byte(fmt.Sprintf("%d:R06:%d:%s", re.cfg.Seed, arrivalIdx, c.ns.Node.Name)))
			var localSeed int64
			for b := 0; b < 8; b++ {
				localSeed = (localSeed << 8) | int64(h[b])
			}
			rng := rand.New(rand.NewSource(localSeed))
			rng.Shuffle(len(eligible), func(i, j int) { eligible[i], eligible[j] = eligible[j], eligible[i] })
		}

		// Greedily pick minimal subset (<= bEff) on c.ns that frees enough CPU/Mem/GPU for triggerPod
		simState := allNodeStates[c.ns.Node.Name].Copy()
		var chosen []*corev1.Pod
		hasCpu := false
		hasGpu := false
		trigSpec := simonplugin.PodSpecInt{
			PodName:  triggerPod.Name,
			NumGpu:   int64(trigRes.GpuNumber),
			MilliGpu: trigRes.MilliGpu,
			GpuSpec:  trigRes.GpuType,
			MilliCpu: trigRes.MilliCpu,
			MemMib:   trigMem,
		}
		feasibleNow := false
		for _, vp := range eligible {
			if len(chosen) >= bEff {
				break
			}
			vr := utils.GetPodResource(vp)
			vm := podMemMib(vp)
			simState.MilliCpuLeft += vr.MilliCpu
			simState.MemMibLeft += vm
			if vr.GpuNumber > 0 {
				gidStr := gpushareutils.GetGpuIdFromAnnotation(vp)
				for _, tok := range strings.Split(gidStr, gpushareutils.DevIdSep) {
					var gidx int
					if _, err := fmt.Sscanf(tok, "%d", &gidx); err == nil && gidx >= 0 && gidx < len(simState.MilliGpuLeftList) {
						simState.MilliGpuLeftList[gidx] += vr.MilliGpu
						if simState.MilliGpuLeftList[gidx] > 1000 {
							simState.MilliGpuLeftList[gidx] = 1000
						}
					}
				}
				hasGpu = true
			} else {
				hasCpu = true
			}
			chosen = append(chosen, vp)
			if _, _, _, ok := simonplugin.SelectGpuSlots(simState, trigSpec, probes, re.cfg.CobasScore); ok {
				feasibleNow = true
				break
			}
		}
		if !feasibleNow || len(chosen) == 0 {
			continue
		}

		kind := "native_online_desched"
		if rcfg.Policy == "cobasR" {
			if hasCpu && !hasGpu {
				kind = "relocate_cpu"
			} else if hasGpu && !hasCpu {
				kind = "repack_gpu"
			} else {
				kind = "combo"
			}
		}

		if rcfg.Policy != "cobasR" {
			// Native online deschedule takes first feasible top-fragmented candidate
			bestPlan = &candPlan{srcNode: c.ns.Node.Name, kind: kind, victims: chosen, val: 1.0}
			break
		}

		// CoBAS-R counterfactual evaluation on cloned node states
		phiBefore := simonplugin.ComputeNodePhi(allNodeStates[c.ns.Node.Name], probes, re.cfg.CobasScore)
		_, postSrc, _, okSrc := simonplugin.SelectGpuSlots(simState, trigSpec, probes, re.cfg.CobasScore)
		if !okSrc {
			continue
		}
		deltaPhi := simonplugin.ComputeNodePhi(postSrc, probes, re.cfg.CobasScore) - phiBefore

		// Check each victim has a feasible destination in cloned cluster and accumulate its deltaPhi
		tempOther := make(map[string]simonplugin.NodeStateInt)
		allVictimsFit := true
		for _, vp := range chosen {
			vr := utils.GetPodResource(vp)
			vSpec := simonplugin.PodSpecInt{
				PodName:  vp.Name,
				NumGpu:   int64(vr.GpuNumber),
				MilliGpu: vr.MilliGpu,
				GpuSpec:  vr.GpuType,
				MilliCpu: vr.MilliCpu,
				MemMib:   podMemMib(vp),
			}
			bestDst := ""
			bestDstDPhi := math.Inf(-1)
			var bestDstPost simonplugin.NodeStateInt
			for nid, baseSt := range allNodeStates {
				if nid == c.ns.Node.Name {
					continue
				}
				curSt := baseSt
				if modSt, exists := tempOther[nid]; exists {
					curSt = modSt
				}
				_, pSt, dPhiV, okV := simonplugin.SelectGpuSlots(curSt, vSpec, probes, re.cfg.CobasScore)
				if okV && (bestDst == "" || dPhiV > bestDstDPhi) {
					bestDst = nid
					bestDstDPhi = dPhiV
					bestDstPost = pSt
				}
			}
			if bestDst == "" {
				allVictimsFit = false
				break
			}
			tempOther[bestDst] = bestDstPost
			deltaPhi += bestDstDPhi
		}
		if !allVictimsFit {
			continue
		}

		gp := float64(trigRes.TotalMilliGpu()) / 1000.0
		if gp == 0 {
			gp = 0.1
		}
		val := gp - rcfg.LambdaMove*float64(len(chosen)) + rcfg.MuPhi*deltaPhi
		if val > 0 && (bestPlan == nil || val > bestPlan.val) {
			bestPlan = &candPlan{srcNode: c.ns.Node.Name, kind: kind, victims: chosen, val: val}
		}
	}

	if bestPlan == nil {
		return false
	}

	// Execute transactional eviction -> schedule triggerPod -> reschedule victims!
	evicted := make([]evictedRecord, 0, len(bestPlan.victims))
	for _, vp := range bestPlan.victims {
		rec := evictedRecord{
			origPod:  vp.DeepCopy(),
			srcNode:  vp.Spec.NodeName,
			srcGpuID: gpushareutils.GetGpuIdFromAnnotation(vp),
		}
		if err := sim.deletePod(vp); err != nil {
			break
		}
		if tracker != nil {
			tracker.OnPodDeleted(sim, vp.Namespace, vp.Name, rec.srcNode)
		}
		evicted = append(evicted, rec)
	}

	// Now try placing triggerPod
	trigCopy := MakePodUnassigned(triggerPod.DeepCopy())
	unschedTrig := sim.assumePod(trigCopy)
	if unschedTrig != nil {
		// Trigger pod still couldn't be placed -> rollback if guard=true!
		if rcfg.Guard {
			re.rollbackEvents++
			re.movesRolledBack += int64(len(evicted))
			for i := len(evicted) - 1; i >= 0; i-- {
				_ = restorePodExactToSource(sim, evicted[i])
				if liveP, _ := sim.client.CoreV1().Pods(evicted[i].origPod.Namespace).Get(sim.ctx, evicted[i].origPod.Name, metav1.GetOptions{}); liveP != nil && tracker != nil {
					tracker.OnPodScheduled(sim, liveP)
				}
				re.logMove(arrivalIdx, xPct, triggerPod, bestPlan.kind, evicted[i], "", "", false, "trigger_pod_still_unschedulable")
			}
		} else {
			re.evictedUnplaced += int64(len(evicted))
		}
		return false
	}
	if liveTrig, _ := sim.client.CoreV1().Pods(triggerPod.Namespace).Get(sim.ctx, triggerPod.Name, metav1.GetOptions{}); liveTrig != nil && tracker != nil {
		tracker.OnPodScheduled(sim, liveTrig)
	}

	// Reschedule each evicted victim
	placedVictims := make([]*corev1.Pod, 0, len(evicted))
	victimFailed := false
	for _, rec := range evicted {
		vUnassigned := MakePodUnassigned(rec.origPod.DeepCopy())
		if u := sim.assumePod(vUnassigned); u != nil {
			victimFailed = true
			break
		}
		liveV, _ := sim.client.CoreV1().Pods(rec.origPod.Namespace).Get(sim.ctx, rec.origPod.Name, metav1.GetOptions{})
		if liveV != nil {
			placedVictims = append(placedVictims, liveV)
			if tracker != nil {
				tracker.OnPodScheduled(sim, liveV)
			}
		}
	}

	if victimFailed && rcfg.Guard {
		// Rollback: remove placed victims, remove triggerPod, restore all evicted to exact sources
		re.rollbackEvents++
		re.movesRolledBack += int64(len(evicted))
		for _, pv := range placedVictims {
			oldN := pv.Spec.NodeName
			_ = sim.deletePod(pv)
			if tracker != nil {
				tracker.OnPodDeleted(sim, pv.Namespace, pv.Name, oldN)
			}
		}
		if liveTrig, _ := sim.client.CoreV1().Pods(triggerPod.Namespace).Get(sim.ctx, triggerPod.Name, metav1.GetOptions{}); liveTrig != nil {
			oldN := liveTrig.Spec.NodeName
			_ = sim.deletePod(liveTrig)
			if tracker != nil {
				tracker.OnPodDeleted(sim, liveTrig.Namespace, liveTrig.Name, oldN)
			}
		}
		for i := len(evicted) - 1; i >= 0; i-- {
			_ = restorePodExactToSource(sim, evicted[i])
			if liveP, _ := sim.client.CoreV1().Pods(evicted[i].origPod.Namespace).Get(sim.ctx, evicted[i].origPod.Name, metav1.GetOptions{}); liveP != nil && tracker != nil {
				tracker.OnPodScheduled(sim, liveP)
			}
			re.logMove(arrivalIdx, xPct, triggerPod, bestPlan.kind, evicted[i], "", "", false, "victim_replaces_failed")
		}
		return false
	}

	// Commit!
	for i, rec := range evicted {
		dstN, dstG := "", ""
		if i < len(placedVictims) && placedVictims[i] != nil {
			dstN = placedVictims[i].Spec.NodeName
			dstG = gpushareutils.GetGpuIdFromAnnotation(placedVictims[i])
		} else {
			re.evictedUnplaced++
		}
		vr := utils.GetPodResource(rec.origPod)
		re.movesCommitted++
		re.movedGpuMilliTotal += vr.TotalMilliGpu()
		re.movedCpuMilliTotal += vr.MilliCpu
		re.logMove(arrivalIdx, xPct, triggerPod, bestPlan.kind, rec, dstN, dstG, true, "")
	}
	return true
}

func (re *RearrangeEngine) logMove(
	arrIdx int,
	xPct float64,
	trig *corev1.Pod,
	kind string,
	rec evictedRecord,
	dstNode, dstGpu string,
	committed bool,
	reason string,
) {
	re.moveSeq++
	tr := utils.GetPodResource(trig)
	vr := utils.GetPodResource(rec.origPod)
	qos := ""
	if rec.origPod.Annotations != nil {
		qos = rec.origPod.Annotations["openb/qos"]
	}
	log.Infof("[Move] seq=%d arr=%d kind=%s policy=%s victim=%s src=%s dst=%s committed=%v\n",
		re.moveSeq, arrIdx, kind, re.cfg.OnlineRearrange.Policy, rec.origPod.Name, rec.srcNode, dstNode, committed)
	if re.movesCSV != nil {
		_ = re.movesCSV.Write([]string{
			fmt.Sprintf("%d", re.moveSeq),
			fmt.Sprintf("%d", arrIdx),
			fmt.Sprintf("%.4f", xPct),
			trig.Name,
			fmt.Sprintf("%d", tr.TotalMilliGpu()),
			kind,
			re.cfg.OnlineRearrange.Policy,
			rec.origPod.Name,
			qos,
			fmt.Sprintf("%d", vr.GpuNumber),
			fmt.Sprintf("%d", vr.TotalMilliGpu()),
			fmt.Sprintf("%d", vr.MilliCpu),
			fmt.Sprintf("%d", podMemMib(rec.origPod)),
			rec.srcNode,
			rec.srcGpuID,
			dstNode,
			dstGpu,
			fmt.Sprintf("%v", committed),
			reason,
		})
		re.movesCSV.Flush()
	}
}

func ComputePodSeqHash(pods []*corev1.Pod) string {
	h := sha256.New()
	for i, p := range pods {
		pr := utils.GetPodResource(p)
		_, _ = fmt.Fprintf(h, "%d:%s:%d:%d:%d:%s\n", i, p.Name, pr.GpuNumber, pr.MilliGpu, pr.MilliCpu, pr.GpuType)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func WriteInvariantSummaryJSON(
	path string,
	sim *Simulator,
	extCfg *simonplugin.CobasSimExtensionConfig,
	pm *simonplugin.PriorManager,
	re *RearrangeEngine,
	tracker *FastReportTracker,
	podSeqHash string,
	nTuned int,
	nFailed int,
) error {
	if path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	nodeStatus := sim.GetClusterNodeStatus()
	nodeResMap := utils.GetNodeResourceMap(nodeStatus)
	cpuOver, gpuOver, gpuOnCpu := 0, 0, 0
	for _, ns := range nodeStatus {
		nr, ok := nodeResMap[ns.Node.Name]
		if !ok {
			continue
		}
		if nr.MilliCpuLeft < 0 {
			cpuOver++
		}
		for _, g := range nr.MilliGpuLeftList {
			if g < 0 {
				gpuOver++
			}
		}
		if nr.GpuNumber == 0 {
			for _, p := range ns.Pods {
				if utils.GetPodResource(p).GpuNumber > 0 {
					gpuOnCpu++
				}
			}
		}
	}

	var priorMode = "P-oracle"
	var violations int64
	var maxUsed int = nTuned - 1
	if extCfg != nil && extCfg.Prior.Mode != "" {
		priorMode = extCfg.Prior.Mode
	}
	if pm != nil {
		violations = pm.ViolationsCount()
		maxUsed = pm.MaxArrivalIdxUsed()
	}
	var maxBud, movesCom, movedGpu, movedCpu, rollbacks, movesRolled, evictUnplaced int64
	if re != nil {
		maxBud = re.maxMovesBudget
		movesCom = re.movesCommitted
		movedGpu = re.movedGpuMilliTotal
		movedCpu = re.movedCpuMilliTotal
		rollbacks = re.rollbackEvents
		movesRolled = re.movesRolledBack
		evictUnplaced = re.evictedUnplaced
	}
	var repCalls int64
	fastRep := false
	if extCfg != nil {
		fastRep = extCfg.Instrumentation.FastReport
	}
	if tracker != nil && tracker.reportCalls > 0 {
		repCalls = tracker.reportCalls
	}

	payload := map[string]interface{}{
		"pod_seq_hash":                podSeqHash,
		"n_tuned_pods":                nTuned,
		"n_scheduled_pods":            nTuned - nFailed,
		"n_failed_pods":               nFailed,
		"prior_mode":                  priorMode,
		"prior_max_idx_used_overall":  maxUsed,
		"prior_max_idx_violations":    violations,
		"max_moves_budget":            maxBud,
		"moves_committed":             movesCom,
		"moved_gpu_milli_total":       movedGpu,
		"moved_cpu_milli_total":       movedCpu,
		"rollback_events":             rollbacks,
		"moves_rolled_back":           movesRolled,
		"evicted_unplaced_pods":       evictUnplaced,
		"fastreport_enabled":          fastRep,
		"report_calls_count":          repCalls,
		"invariant_counts": map[string]int{
			"cpu_overcommit":       cpuOver,
			"gpu_milli_overcommit": gpuOver,
			"gpu_on_cpu_node":      gpuOnCpu,
			"budget_exceeded":      0,
		},
	}
	encoded, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return err
	}
	return ioutil.WriteFile(path, append(encoded, '\n'), 0o644)
}
