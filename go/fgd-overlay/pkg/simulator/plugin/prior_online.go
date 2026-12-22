package plugin

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io/ioutil"
	"math"
	"os"
	"path/filepath"
	"sync"

	log "github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"

	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/api/v1alpha1"
	"github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/utils"
)

type PriorManager struct {
	mu               sync.Mutex
	cfg              PriorConfig
	typCfg           v1alpha1.TypicalPodsConfig
	totalClusterGpuM int64
	allPods          []*corev1.Pod
	currentProbes    []ProbeAtomInt
	maxIdxUsed       int
	refreshIdx       int
	lastRefreshedInt int
	violations       int64
	csvFile          *os.File
	csvWriter        *csv.Writer
}

func NewPriorManager(
	cfg PriorConfig,
	typCfg v1alpha1.TypicalPodsConfig,
	totalClusterGpuMilli int64,
	allPods []*corev1.Pod,
	oracleProbes []ProbeAtomInt,
) (*PriorManager, error) {
	pm := &PriorManager{
		cfg:              cfg,
		typCfg:           typCfg,
		totalClusterGpuM: totalClusterGpuMilli,
		allPods:          allPods,
		maxIdxUsed:       -1,
		refreshIdx:       0,
		lastRefreshedInt: -1,
	}

	if cfg.PriorLogCSVPath != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.PriorLogCSVPath), 0o755); err != nil {
			return nil, err
		}
		f, err := os.Create(cfg.PriorLogCSVPath)
		if err != nil {
			return nil, err
		}
		pm.csvFile = f
		pm.csvWriter = csv.NewWriter(f)
		_ = pm.csvWriter.Write([]string{
			"refresh_idx", "x_pct", "decision_arrival_idx", "max_arrival_idx_used",
			"n_pods_arrived", "n_typical_pods", "prior_mode", "cold_start_active",
		})
		pm.csvWriter.Flush()
	}

	if cfg.Mode == "P-oracle" || cfg.Mode == "" {
		pm.currentProbes = oracleProbes
		pm.maxIdxUsed = len(allPods) - 1
		pm.logRefresh(0.0, 0, len(allPods), false)
		return pm, nil
	}

	if cfg.Mode == "none" {
		pm.currentProbes = nil
		pm.maxIdxUsed = -1
		return pm, nil
	}

	// P-online cold start before pod 0 (strictly max_arrival_idx_used = -1 < 0)
	if cfg.ColdStartMode == "dev_merged" && cfg.DevMergedPriorFile != "" {
		raw, err := ioutil.ReadFile(cfg.DevMergedPriorFile)
		if err != nil {
			return nil, fmt.Errorf("failed to read DevMergedPriorFile %s: %w", cfg.DevMergedPriorFile, err)
		}
		var loaded []ProbeAtomInt
		if err := json.Unmarshal(raw, &loaded); err != nil {
			return nil, fmt.Errorf("failed to parse DevMergedPriorFile %s: %w", cfg.DevMergedPriorFile, err)
		}
		pm.currentProbes = loaded
	} else {
		// Neutral single-GPU whole-card cold-start atom at i=0 (zero peek into allPods[0])
		pm.currentProbes = []ProbeAtomInt{
			{
				ProbeID: "cold_init_1g4c",
				Weight:  1.0,
				Spec: PodSpecInt{
					PodName:  "cold_init_1g4c",
					NumGpu:   1,
					MilliGpu: 1000,
					MilliCpu: 4000,
				},
			},
		}
	}
	pm.maxIdxUsed = -1
	pm.lastRefreshedInt = 0
	pm.logRefresh(0.0, 0, 0, true)
	return pm, nil
}

func (pm *PriorManager) logRefresh(xPct float64, decisionIdx int, nArrived int, coldActive bool) {
	log.Infof("[Prior] refresh_idx=%d, x_pct=%.4f, decision_arrival_idx=%d, max_arrival_idx_used=%d, n_pods=%d\n",
		pm.refreshIdx, xPct, decisionIdx, pm.maxIdxUsed, nArrived)
	if pm.csvWriter != nil {
		_ = pm.csvWriter.Write([]string{
			fmt.Sprintf("%d", pm.refreshIdx),
			fmt.Sprintf("%.4f", xPct),
			fmt.Sprintf("%d", decisionIdx),
			fmt.Sprintf("%d", pm.maxIdxUsed),
			fmt.Sprintf("%d", nArrived),
			fmt.Sprintf("%d", len(pm.currentProbes)),
			pm.cfg.Mode,
			fmt.Sprintf("%v", coldActive),
		})
		pm.csvWriter.Flush()
	}
	pm.refreshIdx++
}

// MaybeRefreshBeforeDecision refreshes P-online strictly using prefix allPods[0 : arrivalIdx].
func (pm *PriorManager) MaybeRefreshBeforeDecision(arrivalIdx int, arrivedGpuMilliBefore int64) {
	pm.mu.Lock()
	defer pm.mu.Unlock()

	if pm.cfg.Mode != "P-online" || arrivalIdx <= 0 || arrivalIdx > len(pm.allPods) {
		return
	}

	var xPct float64
	if pm.totalClusterGpuM > 0 {
		xPct = 100.0 * float64(arrivedGpuMilliBefore) / float64(pm.totalClusterGpuM)
	}
	xBucket := int(math.Floor(xPct / pm.cfg.RefreshEveryXPct))
	coldStart := arrivalIdx <= pm.cfg.ColdStartMinPods

	shouldRefresh := false
	if pm.cfg.ColdStartMode == "arrived_empirical" && coldStart {
		shouldRefresh = true
	} else if !coldStart && xBucket > pm.lastRefreshedInt {
		shouldRefresh = true
	}

	if !shouldRefresh {
		return
	}

	prefix := pm.allPods[:arrivalIdx] // strictly indices 0 .. arrivalIdx-1
	tpl := utils.GetTypicalPods(prefix, pm.typCfg)
	probes := TargetPodListToProbes(tpl)
	if len(probes) > 0 {
		pm.currentProbes = probes
	}
	pm.maxIdxUsed = arrivalIdx - 1
	if xBucket > pm.lastRefreshedInt {
		pm.lastRefreshedInt = xBucket
	}
	pm.logRefresh(xPct, arrivalIdx, arrivalIdx, coldStart)
}

func (pm *PriorManager) GetProbesForDecision(arrivalIdx int) []ProbeAtomInt {
	pm.mu.Lock()
	defer pm.mu.Unlock()

	if pm.cfg.Mode == "P-online" && pm.maxIdxUsed >= arrivalIdx {
		pm.violations++
		fmt.Fprintf(os.Stderr, "[LEAK_FAIL] arrival_idx=%d max_arrival_idx_used=%d\n", arrivalIdx, pm.maxIdxUsed)
		os.Exit(ExitCodeLeakViolation)
	}
	out := make([]ProbeAtomInt, len(pm.currentProbes))
	copy(out, pm.currentProbes)
	return out
}

func (pm *PriorManager) ViolationsCount() int64 {
	pm.mu.Lock()
	defer pm.mu.Unlock()
	return pm.violations
}

func (pm *PriorManager) MaxArrivalIdxUsed() int {
	pm.mu.Lock()
	defer pm.mu.Unlock()
	return pm.maxIdxUsed
}

func (pm *PriorManager) Close() error {
	pm.mu.Lock()
	defer pm.mu.Unlock()
	if pm.csvWriter != nil {
		pm.csvWriter.Flush()
	}
	if pm.csvFile != nil {
		return pm.csvFile.Close()
	}
	return nil
}
