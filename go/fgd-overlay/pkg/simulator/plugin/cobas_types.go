package plugin

import (
	"encoding/json"
	"io/ioutil"
	"sync"

	"sigs.k8s.io/yaml"
)

const (
	CobasScorePluginName       = "CoBASScore"
	SynergyPropScorePluginName = "SynergyPropScore"
	TetrisMemScorePluginName   = "TetrisMemScore"

	ExitCodeOK             = 0
	ExitCodeConfigErr      = 2
	ExitCodeUnsupported    = 3
	ExitCodeLeakViolation  = 5
	ExitCodeInvariantViol  = 6
	ExitCodeInputIntegrity = 7
)

type PriorConfig struct {
	Mode               string  `json:"mode" yaml:"mode"`                             // "P-online" | "P-oracle" | "none"
	ColdStartMode      string  `json:"coldStartMode" yaml:"coldStartMode"`           // "dev_merged" | "arrived_empirical"
	ColdStartMinPods   int     `json:"coldStartMinPods" yaml:"coldStartMinPods"`     // default 50
	DevMergedPriorFile string  `json:"devMergedPriorFile" yaml:"devMergedPriorFile"` // optional path
	RefreshEveryXPct   float64 `json:"refreshEveryXPct" yaml:"refreshEveryXPct"`     // default 1.0
	PriorLogCSVPath    string  `json:"priorLogCsvPath" yaml:"priorLogCsvPath"`
}

type CobasScoreConfig struct {
	Kernel      string  `json:"kernel" yaml:"kernel"`           // "cobas_int" | "fgd"
	DepthK      int     `json:"depthK" yaml:"depthK"`           // <=0 means +inf; else 1, 4, 16, 64
	RolloutTopK int     `json:"rolloutTopK" yaml:"rolloutTopK"` // 0 disabled (default)
	Ablation    string  `json:"ablation" yaml:"ablation"`       // "none" | "noJoint" | "cpu_first"
	MemInCap    bool    `json:"memInCap" yaml:"memInCap"`       // default false
	Eta         float64 `json:"eta" yaml:"eta"`                 // default 1.0
	TieAtol     float64 `json:"tieAtol" yaml:"tieAtol"`         // default 1e-12
}

type OnlineRearrangeConfig struct {
	Enabled              bool    `json:"enabled" yaml:"enabled"`
	Policy               string  `json:"policy" yaml:"policy"`                             // "none"|"cosSim"|"fragOnePod"|"fragMultiPod"|"randomVictim"|"cobasR"|"postFilterPreempt"
	Rho                  float64 `json:"rho" yaml:"rho"`                                   // default 0.02
	MaxMovesPerFailB     int     `json:"maxMovesPerFailB" yaml:"maxMovesPerFailB"`         // default 4
	CandNodesK           int     `json:"candNodesK" yaml:"candNodesK"`                     // default 16
	TriggerMode          string  `json:"triggerMode" yaml:"triggerMode"`                   // "on_failure"|"periodic_1pct_x"|"failure_cooldown"
	CooldownN            int     `json:"cooldownN" yaml:"cooldownN"`                       // default 1
	VictimGpuCap         string  `json:"victimGpuCap" yaml:"victimGpuCap"`                 // "none"|"le_1_gpu"
	Guard                bool    `json:"guard" yaml:"guard"`                               // default true
	AllowRelocateCpuOnly bool    `json:"allowRelocateCpuOnly" yaml:"allowRelocateCpuOnly"` // default true
	AllowRepackGpu       bool    `json:"allowRepackGpu" yaml:"allowRepackGpu"`             // default true
	AllowBePreempt       bool    `json:"allowBePreempt" yaml:"allowBePreempt"`             // default false
	LambdaMove           float64 `json:"lambdaMove" yaml:"lambdaMove"`                     // default 0.05
	MuPhi                float64 `json:"muPhi" yaml:"muPhi"`                               // default 1.0
	NuPreempt            float64 `json:"nuPreempt" yaml:"nuPreempt"`                       // default 1.0
	SolverMs             int     `json:"solverMs" yaml:"solverMs"`                         // 0 deterministic
	MovesCSVPath         string  `json:"movesCsvPath" yaml:"movesCsvPath"`
}

type OfflineDescheduleExtConfig struct {
	PostRetryFailedPods bool `json:"postRetryFailedPods" yaml:"postRetryFailedPods"`
}

type InstrumentationConfig struct {
	OrderedArrival         string `json:"orderedArrival" yaml:"orderedArrival"` // "none"|"creation_time"
	FastReport             bool   `json:"fastReport" yaml:"fastReport"`
	RecordDecisionTiming   bool   `json:"recordDecisionTiming" yaml:"recordDecisionTiming"`
	AllowWallclockSolverMs bool   `json:"allowWallclockSolverMs" yaml:"allowWallclockSolverMs"`
	LogTieSet              bool   `json:"logTieSet" yaml:"logTieSet"`
	ReplayMode             string `json:"replayMode" yaml:"replayMode"` // "static"|"rfc3339_min"
	DecisionTimingCSVPath  string `json:"decisionTimingCsvPath" yaml:"decisionTimingCsvPath"`
	RusageJSONPath         string `json:"rusageJsonPath" yaml:"rusageJsonPath"`
	InvariantJSONPath      string `json:"invariantJsonPath" yaml:"invariantJsonPath"`
	ReplaySummaryJSONPath  string `json:"replaySummaryJsonPath" yaml:"replaySummaryJsonPath"`
}

type CobasSimExtensionConfig struct {
	SchemaVersion        int                        `json:"schemaVersion" yaml:"schemaVersion"`
	Seed                 int64                      `json:"seed" yaml:"seed"`
	Prior                PriorConfig                `json:"prior" yaml:"prior"`
	CobasScore           CobasScoreConfig           `json:"cobasScore" yaml:"cobasScore"`
	OnlineRearrange      OnlineRearrangeConfig      `json:"onlineRearrange" yaml:"onlineRearrange"`
	OfflineDescheduleExt OfflineDescheduleExtConfig `json:"offlineDescheduleExt" yaml:"offlineDescheduleExt"`
	Instrumentation      InstrumentationConfig      `json:"instrumentation" yaml:"instrumentation"`
}

func DefaultCobasSimExtensionConfig() CobasSimExtensionConfig {
	return CobasSimExtensionConfig{
		SchemaVersion: 1,
		Seed:          42,
		Prior: PriorConfig{
			Mode:             "P-oracle",
			ColdStartMode:    "arrived_empirical",
			ColdStartMinPods: 50,
			RefreshEveryXPct: 1.0,
		},
		CobasScore: CobasScoreConfig{
			Kernel:      "cobas_int",
			DepthK:      16,
			RolloutTopK: 0,
			Ablation:    "none",
			MemInCap:    false,
			Eta:         1.0,
			TieAtol:     1e-12,
		},
		OnlineRearrange: OnlineRearrangeConfig{
			Enabled:              false,
			Policy:               "none",
			Rho:                  0.02,
			MaxMovesPerFailB:     4,
			CandNodesK:           16,
			TriggerMode:          "on_failure",
			CooldownN:            1,
			VictimGpuCap:         "none",
			Guard:                true,
			AllowRelocateCpuOnly: true,
			AllowRepackGpu:       true,
			AllowBePreempt:       false,
			LambdaMove:           0.05,
			MuPhi:                1.0,
			NuPreempt:            1.0,
		},
		Instrumentation: InstrumentationConfig{
			OrderedArrival: "none",
			ReplayMode:     "static",
		},
	}
}

func LoadCobasSimExtensionConfig(path string) (*CobasSimExtensionConfig, error) {
	cfg := DefaultCobasSimExtensionConfig()
	if path == "" {
		return &cfg, nil
	}
	raw, err := ioutil.ReadFile(path)
	if err != nil {
		return nil, err
	}
	jsonBytes, err := yaml.YAMLToJSON(raw)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(jsonBytes, &cfg); err != nil {
		return nil, err
	}
	if cfg.CobasScore.Eta == 0 {
		cfg.CobasScore.Eta = 1.0
	}
	if cfg.CobasScore.TieAtol <= 0 {
		cfg.CobasScore.TieAtol = 1e-12
	}
	if cfg.Prior.RefreshEveryXPct <= 0 {
		cfg.Prior.RefreshEveryXPct = 1.0
	}
	if cfg.Prior.ColdStartMinPods <= 0 {
		cfg.Prior.ColdStartMinPods = 50
	}
	return &cfg, nil
}

// Runtimestate shared between Simulator loop and Score/Reserve plugins for a single run.
type ActiveCobasRuntime struct {
	mu            sync.RWMutex
	ExtCfg        *CobasSimExtensionConfig
	PriorMgr      *PriorManager
	CurrentArrIdx int
}

var globalRuntime = &ActiveCobasRuntime{
	ExtCfg: nil,
}

func SetActiveCobasRuntime(cfg *CobasSimExtensionConfig, pm *PriorManager) {
	globalRuntime.mu.Lock()
	defer globalRuntime.mu.Unlock()
	globalRuntime.ExtCfg = cfg
	globalRuntime.PriorMgr = pm
	globalRuntime.CurrentArrIdx = 0
}

func SetActiveDecisionArrivalIdx(idx int) {
	globalRuntime.mu.Lock()
	defer globalRuntime.mu.Unlock()
	globalRuntime.CurrentArrIdx = idx
}

func GetActiveCobasRuntime() (*CobasSimExtensionConfig, *PriorManager, int) {
	globalRuntime.mu.RLock()
	defer globalRuntime.mu.RUnlock()
	return globalRuntime.ExtCfg, globalRuntime.PriorMgr, globalRuntime.CurrentArrIdx
}
