package plugin

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	simontype "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type"
	gpushareutils "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/type/open-gpu-share/utils"
	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/utils"
)

type NodeStateInt struct {
	NodeID           string
	GpuModel         string
	MilliCpuLeft     int64
	MilliCpuCap      int64
	MemMibLeft       int64
	MemMibCap        int64
	MilliGpuLeftList []int64
}

func (n NodeStateInt) Copy() NodeStateInt {
	cp := make([]int64, len(n.MilliGpuLeftList))
	copy(cp, n.MilliGpuLeftList)
	return NodeStateInt{
		NodeID:           n.NodeID,
		GpuModel:         n.GpuModel,
		MilliCpuLeft:     n.MilliCpuLeft,
		MilliCpuCap:      n.MilliCpuCap,
		MemMibLeft:       n.MemMibLeft,
		MemMibCap:        n.MemMibCap,
		MilliGpuLeftList: cp,
	}
}

func (n NodeStateInt) TotalMilliGpuLeft() int64 {
	var s int64
	for _, v := range n.MilliGpuLeftList {
		s += v
	}
	return s
}

func (n NodeStateInt) TotalMilliGpuCap() int64 {
	return int64(len(n.MilliGpuLeftList)) * int64(gpushareutils.MILLI)
}

type PodSpecInt struct {
	PodName    string
	NumGpu     int64
	MilliGpu   int64 // per-card milli in [0, 1000]
	GpuSpec    string
	MilliCpu   int64
	MemMib     int64
	QoS        string
	HasQoS     bool
	CreationTs *int64
	DeletionTs *int64
}

func (p PodSpecInt) TotalGpuEquiv() float64 {
	if p.NumGpu <= 0 || p.MilliGpu <= 0 {
		return 0.0
	}
	return float64(p.NumGpu*p.MilliGpu) / 1000.0
}

type ProbeAtomInt struct {
	ProbeID string
	Spec    PodSpecInt
	Weight  float64
}

func TargetPodListToProbes(tpl simontype.TargetPodList) []ProbeAtomInt {
	out := make([]ProbeAtomInt, 0, len(tpl))
	for idx, tp := range tpl {
		if tp.Percentage <= 0 {
			continue
		}
		out = append(out, ProbeAtomInt{
			ProbeID: fmt.Sprintf("tp_%d", idx),
			Weight:  tp.Percentage,
			Spec: PodSpecInt{
				PodName:  fmt.Sprintf("tp_%d", idx),
				NumGpu:   int64(tp.TargetPodResource.GpuNumber),
				MilliGpu: tp.TargetPodResource.MilliGpu,
				GpuSpec:  tp.TargetPodResource.GpuType,
				MilliCpu: tp.TargetPodResource.MilliCpu,
				MemMib:   0,
			},
		})
	}
	return out
}

func gpuSpecMatches(nodeModel, reqSpec string) bool {
	if reqSpec == "" || reqSpec == "<none>" {
		return true
	}
	if nodeModel == "" {
		return false
	}
	return utils.IsNodeAccessibleToPodByType(nodeModel, reqSpec)
}

func ComputeNodeDepth(node NodeStateInt, probe PodSpecInt, cfg CobasScoreConfig) int64 {
	const infDepth int64 = 1_000_000_000_000

	var gpuDepth int64
	if probe.NumGpu == 0 || probe.MilliGpu == 0 {
		gpuDepth = infDepth
	} else if !gpuSpecMatches(node.GpuModel, probe.GpuSpec) {
		return 0
	} else if probe.NumGpu == 1 && probe.MilliGpu > 0 && probe.MilliGpu < int64(gpushareutils.MILLI) {
		var s int64
		for _, r := range node.MilliGpuLeftList {
			if r >= probe.MilliGpu {
				s += r / probe.MilliGpu
			}
		}
		gpuDepth = s
	} else {
		var fullCards int64
		for _, r := range node.MilliGpuLeftList {
			if r == int64(gpushareutils.MILLI) {
				fullCards++
			}
		}
		if probe.NumGpu > 0 {
			gpuDepth = fullCards / probe.NumGpu
		}
	}

	var cpuDepth int64
	if probe.MilliCpu <= 0 {
		cpuDepth = infDepth
	} else if node.MilliCpuLeft <= 0 {
		cpuDepth = 0
	} else {
		cpuDepth = node.MilliCpuLeft / probe.MilliCpu
	}

	var memDepth int64 = infDepth
	if cfg.MemInCap && probe.MemMib > 0 {
		if node.MemMibLeft <= 0 {
			memDepth = 0
		} else {
			memDepth = node.MemMibLeft / probe.MemMib
		}
	}

	if cfg.Ablation == "noJoint" {
		if cpuDepth < 1 {
			return 0
		}
		if cfg.MemInCap && memDepth < 1 {
			return 0
		}
		return gpuDepth
	}

	ans := gpuDepth
	if cpuDepth < ans {
		ans = cpuDepth
	}
	if cfg.MemInCap && memDepth < ans {
		ans = memDepth
	}
	if ans < 0 {
		return 0
	}
	return ans
}

// Kahan compensated summation for cross-language bit-consistent float64 totals.
func kahanSum(vals []float64) float64 {
	var sum, c float64
	for _, v := range vals {
		y := v - c
		t := sum + y
		c = (t - sum) - y
		sum = t
	}
	return sum
}

func ComputeNodePhi(node NodeStateInt, prior []ProbeAtomInt, cfg CobasScoreConfig) float64 {
	if len(prior) == 0 {
		return 0.0
	}
	terms := make([]float64, 0, len(prior))
	fg := float64(node.TotalMilliGpuLeft()) / 1000.0

	for _, atom := range prior {
		if atom.Weight <= 0 {
			continue
		}
		wm := atom.Spec.TotalGpuEquiv()
		if wm <= 0 {
			continue
		}
		if cfg.Ablation == "cpu_first" {
			cpuOK := true
			if atom.Spec.MilliCpu > 0 && node.MilliCpuLeft < atom.Spec.MilliCpu {
				cpuOK = false
			}
			var shortVal float64
			if !cpuOK && fg > 0 {
				if fg >= wm {
					shortVal = wm
				} else {
					shortVal = fg
				}
			}
			terms = append(terms, -atom.Weight*shortVal)
		} else {
			dep := ComputeNodeDepth(node, atom.Spec, cfg)
			if cfg.DepthK > 0 && dep > int64(cfg.DepthK) {
				dep = int64(cfg.DepthK)
			}
			terms = append(terms, atom.Weight*float64(dep)*wm)
		}
	}
	return kahanSum(terms)
}

func SelectGpuSlots(node NodeStateInt, pod PodSpecInt, prior []ProbeAtomInt, cfg CobasScoreConfig) (gpuID string, postNode NodeStateInt, deltaPhi float64, feasible bool) {
	if node.MilliCpuLeft < pod.MilliCpu {
		return "", NodeStateInt{}, 0, false
	}
	if pod.MemMib > 0 && node.MemMibCap > 0 && node.MemMibLeft < pod.MemMib {
		return "", NodeStateInt{}, 0, false
	}
	if pod.MemMib > 0 && cfg.MemInCap && node.MemMibLeft < pod.MemMib {
		return "", NodeStateInt{}, 0, false
	}

	tieAtol := cfg.TieAtol
	if tieAtol <= 0 {
		tieAtol = 1e-12
	}
	basePhi := ComputeNodePhi(node, prior, cfg)

	// Pure CPU pod
	if pod.NumGpu == 0 || pod.MilliGpu == 0 {
		post := node.Copy()
		post.MilliCpuLeft -= pod.MilliCpu
		post.MemMibLeft -= pod.MemMib
		postPhi := ComputeNodePhi(post, prior, cfg)
		return "", post, postPhi - basePhi, true
	}

	if len(node.MilliGpuLeftList) == 0 || !gpuSpecMatches(node.GpuModel, pod.GpuSpec) {
		return "", NodeStateInt{}, 0, false
	}

	// Sub-GPU shared card
	if pod.NumGpu == 1 && pod.MilliGpu > 0 && pod.MilliGpu < int64(gpushareutils.MILLI) {
		bestIdx := -1
		var bestPost NodeStateInt
		bestPhi := math.Inf(-1)
		var bestRem int64 = math.MaxInt64

		for idx, r := range node.MilliGpuLeftList {
			if r >= pod.MilliGpu {
				cand := node.Copy()
				cand.MilliCpuLeft -= pod.MilliCpu
				cand.MemMibLeft -= pod.MemMib
				cand.MilliGpuLeftList[idx] = r - pod.MilliGpu
				cPhi := ComputeNodePhi(cand, prior, cfg)
				rem := cand.MilliGpuLeftList[idx]

				scale := 1.0
				if !math.IsInf(bestPhi, 0) && math.Abs(bestPhi) > 1.0 {
					scale = math.Abs(bestPhi)
				}
				tol := tieAtol * scale
				if bestIdx == -1 || (cPhi-bestPhi) > tol {
					bestIdx = idx
					bestPost = cand
					bestPhi = cPhi
					bestRem = rem
				} else if math.Abs(cPhi-bestPhi) <= tol {
					if rem < bestRem || (rem == bestRem && idx < bestIdx) {
						bestIdx = idx
						bestPost = cand
						bestPhi = cPhi
						bestRem = rem
					}
				}
			}
		}
		if bestIdx == -1 {
			return "", NodeStateInt{}, 0, false
		}
		return strconv.Itoa(bestIdx), bestPost, bestPhi - basePhi, true
	}

	// Whole or multi-GPU exclusive cards (require r == 1000)
	chosen := make([]string, 0, pod.NumGpu)
	post := node.Copy()
	post.MilliCpuLeft -= pod.MilliCpu
	post.MemMibLeft -= pod.MemMib
	for idx, r := range node.MilliGpuLeftList {
		if r == int64(gpushareutils.MILLI) && int64(len(chosen)) < pod.NumGpu {
			chosen = append(chosen, strconv.Itoa(idx))
			post.MilliGpuLeftList[idx] = int64(gpushareutils.MILLI) - pod.MilliGpu
		}
	}
	if int64(len(chosen)) < pod.NumGpu {
		return "", NodeStateInt{}, 0, false
	}
	postPhi := ComputeNodePhi(post, prior, cfg)
	return strings.Join(chosen, gpushareutils.DevIdSep), post, postPhi - basePhi, true
}

func EvaluateCobasPlacement(nodes []NodeStateInt, pod PodSpecInt, prior []ProbeAtomInt, cfg CobasScoreConfig) (scores map[string]float64, gpuIDByNode map[string]string, chosenNodeID string, tiedNodeIDs []string) {
	scores = make(map[string]float64, len(nodes))
	gpuIDByNode = make(map[string]string, len(nodes))
	postByNode := make(map[string]NodeStateInt, len(nodes))

	eta := cfg.Eta
	if eta == 0 {
		eta = 1.0
	}
	tieAtol := cfg.TieAtol
	if tieAtol <= 0 {
		tieAtol = 1e-12
	}
	gp := pod.TotalGpuEquiv()

	sortedNodes := make([]NodeStateInt, len(nodes))
	copy(sortedNodes, nodes)
	sort.Slice(sortedNodes, func(i, j int) bool {
		return sortedNodes[i].NodeID < sortedNodes[j].NodeID
	})

	for _, n := range sortedNodes {
		gid, post, dphi, ok := SelectGpuSlots(n, pod, prior, cfg)
		if ok {
			scores[n.NodeID] = gp + eta*dphi
			gpuIDByNode[n.NodeID] = gid
			postByNode[n.NodeID] = post
		}
	}
	if len(scores) == 0 {
		return scores, gpuIDByNode, "", nil
	}

	// Optional 1-step greedy rollout lookahead over top-K nodes
	if cfg.RolloutTopK > 0 && len(prior) > 0 {
		type candPair struct {
			id string
			sc float64
		}
		cands := make([]candPair, 0, len(scores))
		for id, sc := range scores {
			cands = append(cands, candPair{id: id, sc: sc})
		}
		sort.Slice(cands, func(i, j int) bool {
			if math.Abs(cands[i].sc-cands[j].sc) > tieAtol {
				return cands[i].sc > cands[j].sc
			}
			return cands[i].id < cands[j].id
		})
		topM := cfg.RolloutTopK
		if topM > len(cands) {
			topM = len(cands)
		}
		nodeIdx := make(map[string]int, len(sortedNodes))
		for idx, n := range sortedNodes {
			nodeIdx[n.NodeID] = idx
		}
		minRollout := math.Inf(1)
		for i := 0; i < topM; i++ {
			cid := cands[i].id
			baseVal := cands[i].sc
			var step2Terms []float64
			for _, atom := range prior {
				if atom.Weight <= 0 || atom.Spec.TotalGpuEquiv() <= 0 {
					continue
				}
				bestStep2 := math.Inf(-1)
				for _, u := range sortedNodes {
					uState := u
					if u.NodeID == cid {
						uState = postByNode[cid]
					}
					_, _, dphi2, ok2 := SelectGpuSlots(uState, atom.Spec, prior, cfg)
					if ok2 {
						val2 := atom.Spec.TotalGpuEquiv() + eta*dphi2
						if val2 > bestStep2 {
							bestStep2 = val2
						}
					}
				}
				if !math.IsInf(bestStep2, -1) {
					step2Terms = append(step2Terms, atom.Weight*bestStep2)
				}
			}
			rVal := baseVal + kahanSum(step2Terms)
			scores[cid] = rVal
			if rVal < minRollout {
				minRollout = rVal
			}
		}
		for i := topM; i < len(cands); i++ {
			if scores[cands[i].id] >= minRollout {
				scores[cands[i].id] = minRollout - 1e-6 - float64(i)*1e-9
			}
		}
	}

	vMax := math.Inf(-1)
	for _, sc := range scores {
		if sc > vMax {
			vMax = sc
		}
	}
	tol := tieAtol * math.Max(1.0, math.Abs(vMax))
	for id, sc := range scores {
		if (vMax - sc) <= tol {
			tiedNodeIDs = append(tiedNodeIDs, id)
		}
	}
	sort.Strings(tiedNodeIDs)
	chosenNodeID = tiedNodeIDs[0]
	return scores, gpuIDByNode, chosenNodeID, tiedNodeIDs
}

// ComputeSynergyPropScore implements B-SYN (S16): -|C'/C_cap - G'/G_cap|.
func ComputeSynergyPropScore(node NodeStateInt, pod PodSpecInt) (score float64, gpuID string, feasible bool) {
	if node.MilliCpuLeft < pod.MilliCpu || node.MilliCpuCap <= 0 {
		return 0, "", false
	}
	if pod.MemMib > 0 && node.MemMibCap > 0 && node.MemMibLeft < pod.MemMib {
		return 0, "", false
	}
	cFrac := float64(node.MilliCpuLeft-pod.MilliCpu) / float64(node.MilliCpuCap)
	gCap := node.TotalMilliGpuCap()
	if gCap == 0 {
		if pod.NumGpu > 0 && pod.MilliGpu > 0 {
			return 0, "", false
		}
		return -cFrac, "", true
	}
	gid, post, _, ok := SelectGpuSlots(node, pod, nil, CobasScoreConfig{Eta: 1.0, TieAtol: 1e-12})
	if !ok {
		return 0, "", false
	}
	gFrac := float64(post.TotalMilliGpuLeft()) / float64(gCap)
	return -math.Abs(cFrac - gFrac), gid, true
}

// ComputeTetrisMemScore implements B-TET (S17): normalized 3D dot product alignment.
func ComputeTetrisMemScore(node NodeStateInt, pod PodSpecInt) (score float64, gpuID string, feasible bool) {
	if node.MilliCpuLeft < pod.MilliCpu || node.MilliCpuCap <= 0 {
		return 0, "", false
	}
	if pod.MemMib > 0 && node.MemMibCap > 0 && node.MemMibLeft < pod.MemMib {
		return 0, "", false
	}
	gid, _, _, ok := SelectGpuSlots(node, pod, nil, CobasScoreConfig{Eta: 1.0, TieAtol: 1e-12})
	if !ok {
		return 0, "", false
	}
	cTerm := (float64(pod.MilliCpu) / float64(node.MilliCpuCap)) * (float64(node.MilliCpuLeft) / float64(node.MilliCpuCap))
	var gTerm float64
	gCap := node.TotalMilliGpuCap()
	if gCap > 0 {
		gReq := float64(pod.NumGpu * pod.MilliGpu)
		gTerm = (gReq / float64(gCap)) * (float64(node.TotalMilliGpuLeft()) / float64(gCap))
	}
	var mTerm float64
	if node.MemMibCap > 0 {
		mTerm = (float64(pod.MemMib) / float64(node.MemMibCap)) * (float64(node.MemMibLeft) / float64(node.MemMibCap))
	}
	return cTerm + gTerm + mTerm, gid, true
}
