package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io/ioutil"
	"os"
	"runtime"
	"sort"

	simonplugin "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/simulator/plugin"
)

type vecParams struct {
	Dims          []string `json:"dims"`
	DepthK        int      `json:"depth_k"`
	Eta           float64  `json:"eta"`
	Ablation      string   `json:"ablation"`
	HardFilterMem bool     `json:"hard_filter_mem"`
	TieAtol       float64  `json:"tie_atol"`
}

type vecNode struct {
	NodeID       string  `json:"node_id"`
	GpuModel     string  `json:"gpu_model"`
	GpuMilliLeft []int64 `json:"gpu_milli_left"`
	FreeCpuMilli int64   `json:"free_cpu_milli"`
	FreeMem      int64   `json:"free_mem"`
}

type vecJob struct {
	JobID       string `json:"job_id"`
	NumGpu      int64  `json:"num_gpu"`
	GpuMilli    int64  `json:"gpu_milli"`
	GpuModelReq string `json:"gpu_model_req"`
	CpuMilli    int64  `json:"cpu_milli"`
	MemReq      int64  `json:"mem_req"`
}

type vecProbe struct {
	ProbeID     string  `json:"probe_id"`
	Weight      float64 `json:"weight"`
	NumGpu      int64   `json:"num_gpu"`
	GpuMilli    int64   `json:"gpu_milli"`
	GpuModelReq string  `json:"gpu_model_req"`
	CpuMilli    int64   `json:"cpu_milli"`
	MemReq      int64   `json:"mem_req"`
}

type vecEntry struct {
	VectorID string     `json:"vector_id"`
	Category string     `json:"category"`
	Params   vecParams  `json:"params"`
	Nodes    []vecNode  `json:"nodes"`
	Job      vecJob     `json:"job"`
	Prior    []vecProbe `json:"prior"`
}

type vecFile struct {
	SchemaVersion int        `json:"schema_version"`
	DimSetID      string     `json:"dim_set_id"`
	Vectors       []vecEntry `json:"vectors"`
}

type VectorEvalResponse struct {
	VectorID          string             `json:"vector_id"`
	FeasibleActionIDs []string           `json:"feasible_action_ids"`
	ScoresByAction    map[string]float64 `json:"scores_by_action"`
	ChosenActionID    *string            `json:"chosen_action_id"`
}

type BatchEvalOutput struct {
	BinarySHA256 string               `json:"binary_sha256"`
	GoVersion    string               `json:"go_version"`
	Results      []VectorEvalResponse `json:"results"`
}

func selfSHA256() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	raw, err := ioutil.ReadFile(exe)
	if err != nil {
		return ""
	}
	h := sha256.Sum256(raw)
	return hex.EncodeToString(h[:])
}

func main() {
	inPath := flag.String("conformance-in", "", "Input vector JSON file")
	outPath := flag.String("conformance-out", "", "Output batch evaluation JSON file")
	flag.Parse()

	if *inPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: cobas-scoredump --conformance-in <in.json> --conformance-out <out.json>")
		os.Exit(2)
	}

	raw, err := ioutil.ReadFile(*inPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read error: %v\n", err)
		os.Exit(1)
	}
	var vf vecFile
	if err := json.Unmarshal(raw, &vf); err != nil {
		fmt.Fprintf(os.Stderr, "json error: %v\n", err)
		os.Exit(1)
	}

	out := BatchEvalOutput{
		BinarySHA256: selfSHA256(),
		GoVersion:    runtime.Version(),
		Results:      make([]VectorEvalResponse, 0, len(vf.Vectors)),
	}

	for _, v := range vf.Vectors {
		memInDims := false
		for _, d := range v.Params.Dims {
			if d == "mem" {
				memInDims = true
			}
		}
		cfg := simonplugin.CobasScoreConfig{
			Kernel:   "cobas_int",
			DepthK:   v.Params.DepthK,
			Ablation: v.Params.Ablation,
			MemInCap: memInDims,
			Eta:      v.Params.Eta,
			TieAtol:  v.Params.TieAtol,
		}
		nodes := make([]simonplugin.NodeStateInt, 0, len(v.Nodes))
		for _, n := range v.Nodes {
			var memCap int64
			if v.Params.HardFilterMem || memInDims {
				memCap = n.FreeMem + 1024
			}
			nodes = append(nodes, simonplugin.NodeStateInt{
				NodeID:           n.NodeID,
				GpuModel:         n.GpuModel,
				MilliCpuLeft:     n.FreeCpuMilli,
				MilliCpuCap:      n.FreeCpuMilli,
				MemMibLeft:       n.FreeMem,
				MemMibCap:        memCap,
				MilliGpuLeftList: n.GpuMilliLeft,
			})
		}
		pod := simonplugin.PodSpecInt{
			PodName:  v.Job.JobID,
			NumGpu:   v.Job.NumGpu,
			MilliGpu: v.Job.GpuMilli,
			GpuSpec:  v.Job.GpuModelReq,
			MilliCpu: v.Job.CpuMilli,
			MemMib:   v.Job.MemReq,
		}
		probes := make([]simonplugin.ProbeAtomInt, 0, len(v.Prior))
		for _, p := range v.Prior {
			probes = append(probes, simonplugin.ProbeAtomInt{
				ProbeID: p.ProbeID,
				Weight:  p.Weight,
				Spec: simonplugin.PodSpecInt{
					PodName:  p.ProbeID,
					NumGpu:   p.NumGpu,
					MilliGpu: p.GpuMilli,
					GpuSpec:  p.GpuModelReq,
					MilliCpu: p.CpuMilli,
					MemMib:   p.MemReq,
				},
			})
		}

		scores, _, chosenNode, _ := simonplugin.EvaluateCobasPlacement(nodes, pod, probes, cfg)
		actScores := make(map[string]float64, len(scores))
		feas := make([]string, 0, len(scores))
		for nid, sc := range scores {
			aid := "place:" + nid
			actScores[aid] = sc
			feas = append(feas, aid)
		}
		sort.Strings(feas)
		var chosenPtr *string
		if chosenNode != "" {
			c := "place:" + chosenNode
			chosenPtr = &c
		}
		out.Results = append(out.Results, VectorEvalResponse{
			VectorID:          v.VectorID,
			FeasibleActionIDs: feas,
			ScoresByAction:    actScores,
			ChosenActionID:    chosenPtr,
		})
	}

	encoded, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "marshal error: %v\n", err)
		os.Exit(1)
	}
	if err := ioutil.WriteFile(*outPath, append(encoded, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "write error: %v\n", err)
		os.Exit(1)
	}
}
