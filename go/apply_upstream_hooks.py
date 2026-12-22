"""Apply clean, deterministic CoBAS + FastReport hooks to an upstream
`kubernetes-scheduler-simulator` tree checked out at commit `8f3d641`.

Used to generate `go/patches/0001-cobas-plugin-and-fastreport.patch` and verify clean builds.
"""
from __future__ import annotations

import sys
from pathlib import Path


def patch_file(path: Path, old: str, new: str) -> None:
    txt = path.read_text(encoding="utf-8")
    if old not in txt:
        raise RuntimeError(f"Target snippet not found in {path}:\n{old[:200]}")
    if txt.count(old) != 1:
        raise RuntimeError(f"Target snippet matched {txt.count(old)} times in {path}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")


def main() -> None:
    sim = Path(sys.argv[1]).resolve()

    # 1. pkg/type/const.go
    patch_file(
        sim / "pkg/type/const.go",
        '\tBestFitScorePluginName       = "BestFitScore"\n\tFGDScorePluginName           = "FGDScore"',
        '\tBestFitScorePluginName       = "BestFitScore"\n\tFGDScorePluginName           = "FGDScore"\n\tCobasScorePluginName         = "CoBASScore"\n\tSynergyPropScorePluginName   = "SynergyPropScore"\n\tTetrisMemScorePluginName     = "TetrisMemScore"',
    )

    # 2. cmd/apply/apply.go
    patch_file(
        sim / "cmd/apply/apply.go",
        '\tApplyCmd.Flags().StringSliceVarP(&options.ExtendedResources, "extended-resources", "e", nil, "show extended resources when reporting, e.g. open-local, gpu")',
        '\tApplyCmd.Flags().StringSliceVarP(&options.ExtendedResources, "extended-resources", "e", nil, "show extended resources when reporting, e.g. open-local, gpu")\n'
        '\tApplyCmd.Flags().StringVar(&options.CobasExtConfigFile, "cobas-ext-config", "", "path to CoBAS extension config JSON/YAML")\n'
        '\tApplyCmd.Flags().BoolVar(&options.FastReport, "fastreport", false, "enable O(1) incremental cluster frag report")\n'
        '\tApplyCmd.Flags().BoolVar(&options.RecordDecisionTiming, "record-decision-timing", false, "record monotonic per-decision timing")',
    )

    # 3. pkg/apply/apply.go
    patch_file(
        sim / "pkg/apply/apply.go",
        "type Options struct {\n\tSimonConfig                string\n\tDefaultSchedulerConfigFile string\n\tUseGreed                   bool\n\tInteractive                bool\n\tExtendedResources          []string\n}",
        "type Options struct {\n\tSimonConfig                string\n\tDefaultSchedulerConfigFile string\n\tUseGreed                   bool\n\tInteractive                bool\n\tExtendedResources          []string\n\tCobasExtConfigFile         string\n\tFastReport                 bool\n\tRecordDecisionTiming       bool\n}",
    )
    patch_file(
        sim / "pkg/apply/apply.go",
        "type Applier struct {\n\tcluster           v1alpha1.Cluster\n\tappList           []v1alpha1.AppInfo\n\tschedulerConfig   string\n\tuseGreed          bool\n\tinteractive       bool\n\textendedResources []string\n\tcustomConfig      v1alpha1.CustomConfig\n}",
        "type Applier struct {\n\tcluster              v1alpha1.Cluster\n\tappList              []v1alpha1.AppInfo\n\tschedulerConfig      string\n\tuseGreed             bool\n\tinteractive          bool\n\textendedResources    []string\n\tcustomConfig         v1alpha1.CustomConfig\n\tcobasExtConfigFile   string\n\tfastReport           bool\n\trecordDecisionTiming bool\n}",
    )
    patch_file(
        sim / "pkg/apply/apply.go",
        "\t\textendedResources: opts.ExtendedResources,\n\t}",
        "\t\textendedResources:    opts.ExtendedResources,\n\t\tcobasExtConfigFile:   opts.CobasExtConfigFile,\n\t\tfastReport:           opts.FastReport,\n\t\trecordDecisionTiming: opts.RecordDecisionTiming,\n\t}",
    )
    patch_file(
        sim / "pkg/apply/apply.go",
        "\tresult, err = simulator.Simulate(clusterResource, selectedResourceList, simulator.WithSchedulerConfig(applier.schedulerConfig), simulator.WithKubeConfig(applier.cluster.KubeConfig), simulator.WithCustomConfig(applier.customConfig))",
        "\tresult, err = simulator.Simulate(clusterResource, selectedResourceList, simulator.WithSchedulerConfig(applier.schedulerConfig), simulator.WithKubeConfig(applier.cluster.KubeConfig), simulator.WithCustomConfig(applier.customConfig), simulator.WithCobasExtConfig(applier.cobasExtConfigFile, applier.fastReport, applier.recordDecisionTiming))",
    )

    # 4. pkg/simulator/analysis.go: use evalTypicalPods when set so P-online scheduling does not alter the ground-truth evaluation yardstick
    patch_file(
        sim / "pkg/simulator/analysis.go",
        "func (sim *Simulator) NodeGpuFragAmount(nodeRes simontype.NodeResource) utils.FragAmount {\n\tif len(sim.typicalPods) <= 0 {",
        "func (sim *Simulator) NodeGpuFragAmount(nodeRes simontype.NodeResource) utils.FragAmount {\n\ttyp := sim.typicalPods\n\tif len(sim.evalTypicalPods) > 0 {\n\t\ttyp = sim.evalTypicalPods\n\t}\n\tif len(typ) <= 0 {",
    )
    patch_file(
        sim / "pkg/simulator/analysis.go",
        "\t\tfrag := utils.NodeGpuShareFragAmount(nodeRes, sim.typicalPods)",
        "\t\tfrag := utils.NodeGpuShareFragAmount(nodeRes, typ)",
    )

    # 5. pkg/simulator/simulator.go
    patch_file(
        sim / "pkg/simulator/simulator.go",
        "\ttypicalPods     simontype.TargetPodList\n\tskylinePods     simontype.SkylinePodList",
        "\ttypicalPods     simontype.TargetPodList\n\tevalTypicalPods simontype.TargetPodList\n\tskylinePods     simontype.SkylinePodList\n\tcobasExtCfg     *simonplugin.CobasSimExtensionConfig\n\tpriorMgr        *simonplugin.PriorManager\n\trearrangeEng    *RearrangeEngine\n\tfastTracker     *FastReportTracker",
    )
    patch_file(
        sim / "pkg/simulator/simulator.go",
        "type simulatorOptions struct {\n\tkubeconfig      string\n\tschedulerConfig string\n\tcustomConfig    v1alpha1.CustomConfig\n}",
        "type simulatorOptions struct {\n\tkubeconfig           string\n\tschedulerConfig      string\n\tcustomConfig         v1alpha1.CustomConfig\n\tcobasExtConfigFile   string\n\tfastReport           bool\n\trecordDecisionTiming bool\n}",
    )
    patch_file(
        sim / "pkg/simulator/simulator.go",
        "\tsim := &Simulator{\n\t\tclient:          client,\n\t\tinformerFactory: sharedInformerFactory,\n\t\tctx:             ctx,\n\t\tcancelFunc:      cancel,\n\t\tcustomConfig:    options.customConfig,\n\t}",
        "\tsim := &Simulator{\n\t\tclient:          client,\n\t\tinformerFactory: sharedInformerFactory,\n\t\tctx:             ctx,\n\t\tcancelFunc:      cancel,\n\t\tcustomConfig:    options.customConfig,\n\t}\n"
        "\tif options.cobasExtConfigFile != \"\" || options.fastReport || options.recordDecisionTiming {\n"
        "\t\textCfg, lerr := simonplugin.LoadCobasSimExtensionConfig(options.cobasExtConfigFile)\n"
        "\t\tif lerr != nil {\n"
        "\t\t\treturn nil, lerr\n"
        "\t\t}\n"
        "\t\tif options.fastReport {\n"
        "\t\t\textCfg.Instrumentation.FastReport = true\n"
        "\t\t}\n"
        "\t\tif options.recordDecisionTiming {\n"
        "\t\t\textCfg.Instrumentation.RecordDecisionTiming = true\n"
        "\t\t}\n"
        "\t\tsim.cobasExtCfg = extCfg\n"
        "\t\tif extCfg.Instrumentation.FastReport {\n"
        "\t\t\tsim.fastTracker = NewFastReportTracker()\n"
        "\t\t}\n"
        "\t}",
    )
    patch_file(
        sim / "pkg/simulator/simulator.go",
        "\t\tsimontype.FGDScorePluginName: func(configuration runtime.Object, handle framework.Handle) (framework.Plugin, error) {\n\t\t\treturn simonplugin.NewFGDScorePlugin(configuration, handle, &sim.typicalPods)\n\t\t},\n\t}",
        "\t\tsimontype.FGDScorePluginName: func(configuration runtime.Object, handle framework.Handle) (framework.Plugin, error) {\n\t\t\treturn simonplugin.NewFGDScorePlugin(configuration, handle, &sim.typicalPods)\n\t\t},\n"
        "\t\tsimontype.CobasScorePluginName: func(configuration runtime.Object, handle framework.Handle) (framework.Plugin, error) {\n"
        "\t\t\treturn simonplugin.NewCoBASScorePlugin(configuration, handle, &sim.typicalPods)\n"
        "\t\t},\n"
        "\t\tsimontype.SynergyPropScorePluginName: func(configuration runtime.Object, handle framework.Handle) (framework.Plugin, error) {\n"
        "\t\t\treturn simonplugin.NewSynergyPropScorePlugin(configuration, handle, &sim.typicalPods)\n"
        "\t\t},\n"
        "\t\tsimontype.TetrisMemScorePluginName: func(configuration runtime.Object, handle framework.Handle) (framework.Plugin, error) {\n"
        "\t\t\treturn simonplugin.NewTetrisMemScorePlugin(configuration, handle, &sim.typicalPods)\n"
        "\t\t},\n\t}",
    )
    patch_file(
        sim / "pkg/simulator/simulator.go",
        "func WithCustomConfig(customConfig v1alpha1.CustomConfig) Option {\n\treturn func(o *simulatorOptions) {\n\t\to.customConfig = customConfig\n\t}\n}",
        "func WithCustomConfig(customConfig v1alpha1.CustomConfig) Option {\n\treturn func(o *simulatorOptions) {\n\t\to.customConfig = customConfig\n\t}\n}\n\n"
        "func WithCobasExtConfig(cfgFile string, fastReport bool, recordTiming bool) Option {\n\treturn func(o *simulatorOptions) {\n\t\to.cobasExtConfigFile = cfgFile\n\t\to.fastReport = fastReport\n\t\to.recordDecisionTiming = recordTiming\n\t}\n}",
    )
    old_sched = """func (sim *Simulator) SchedulePods(pods []*corev1.Pod) []simontype.UnscheduledPod {
\tvar failedPods []simontype.UnscheduledPod
\tsim.arrPodGpuMilli = 0
\tfor i, pod := range pods {
\t\tif IsPodMarkedUnscheduledAnno(pod) {
\t\t\tlog.Infof("[%d] pod(%s) has unscheduled annotation\\n", i, utils.GeneratePodKey(pod))
\t\t\tfailedPods = append(failedPods, simontype.UnscheduledPod{
\t\t\t\tPod:    pod,
\t\t\t\tReason: fmt.Sprintf("pod(%s) has unscheduled annotation", utils.GeneratePodKey(pod)),
\t\t\t})
\t\t\tcontinue
\t\t}

\t\tdeletionTime := gpushareutils.GetDeletionTimeFromPodAnnotation(pod)
\t\tif deletionTime == nil {
\t\t\tpodRes := utils.GetPodResource(pod)
\t\t\tsim.arrPodGpuMilli += podRes.TotalMilliGpu()
\t\t\tlog.Infof("[%d] attempt to create pod(%s)\\n", i, utils.GeneratePodKey(pod))
\t\t\tif unscheduledPod := sim.assumePod(pod); unscheduledPod != nil {
\t\t\t\tlog.Infof("[%d] failed to schedule pod(%s): %s\\n", i, utils.GeneratePodKey(pod), utils.GetPodResource(pod).Repr())
\t\t\t\tfailedPods = append(failedPods, *unscheduledPod)
\t\t\t}
\t\t} else {
\t\t\tlog.Infof("[%d] attempt to delete pod(%s)\\n", i, utils.GeneratePodKey(pod))
\t\t\tif err := sim.deletePod(pod); err != nil {
\t\t\t\tlog.Errorf("failed to delete pod(%s)\\n", utils.GeneratePodKey(pod))
\t\t\t}
\t\t}
\t\tsim.ClusterGpuFragReport()
\t\t// sim.ReportFragBasedOnSkyline()
\t}
\treturn failedPods
}"""
    new_sched = """func (sim *Simulator) SchedulePods(pods []*corev1.Pod) []simontype.UnscheduledPod {
\tvar failedPods []simontype.UnscheduledPod
\tsim.arrPodGpuMilli = 0
\tif len(sim.evalTypicalPods) == 0 && len(sim.typicalPods) > 0 {
\t\tsim.evalTypicalPods = make(simontype.TargetPodList, len(sim.typicalPods))
\t\tcopy(sim.evalTypicalPods, sim.typicalPods)
\t}
\tvar podSeqHash string
\tif sim.cobasExtCfg != nil && sim.priorMgr == nil {
\t\tpodSeqHash = ComputePodSeqHash(pods)
\t\toracleProbes := simonplugin.TargetPodListToProbes(sim.evalTypicalPods)
\t\tpm, err := simonplugin.NewPriorManager(sim.cobasExtCfg.Prior, sim.customConfig.TypicalPodsConfig, sim.nodeTotalMilliGpu, pods, oracleProbes)
\t\tif err != nil {
\t\t\tlog.Fatalf("NewPriorManager failed: %v", err)
\t\t}
\t\tsim.priorMgr = pm
\t\tsimonplugin.SetActiveCobasRuntime(sim.cobasExtCfg, sim.priorMgr)
\t\tif sim.cobasExtCfg.OnlineRearrange.Enabled {
\t\t\tre, rerr := NewRearrangeEngine(*sim.cobasExtCfg, len(pods), sim.priorMgr)
\t\t\tif rerr != nil {
\t\t\t\tlog.Fatalf("NewRearrangeEngine failed: %v", rerr)
\t\t\t}
\t\t\tsim.rearrangeEng = re
\t\t}
\t}
\tif sim.fastTracker != nil {
\t\tsim.fastTracker.InitFromCluster(sim)
\t}
\tfor i, pod := range pods {
\t\tif IsPodMarkedUnscheduledAnno(pod) {
\t\t\tlog.Infof("[%d] pod(%s) has unscheduled annotation\\n", i, utils.GeneratePodKey(pod))
\t\t\tfailedPods = append(failedPods, simontype.UnscheduledPod{
\t\t\t\tPod:    pod,
\t\t\t\tReason: fmt.Sprintf("pod(%s) has unscheduled annotation", utils.GeneratePodKey(pod)),
\t\t\t})
\t\t\tcontinue
\t\t}

\t\tdeletionTime := gpushareutils.GetDeletionTimeFromPodAnnotation(pod)
\t\tif deletionTime == nil {
\t\t\tif sim.priorMgr != nil {
\t\t\t\tsim.priorMgr.MaybeRefreshBeforeDecision(i, sim.arrPodGpuMilli)
\t\t\t\tsimonplugin.SetActiveDecisionArrivalIdx(i)
\t\t\t\tif sim.cobasExtCfg != nil && sim.cobasExtCfg.Prior.Mode == "P-online" {
\t\t\t\t\tprobesNow := sim.priorMgr.GetProbesForDecision(i)
\t\t\t\t\ttplNow := make(simontype.TargetPodList, 0, len(probesNow))
\t\t\t\t\tfor _, pa := range probesNow {
\t\t\t\t\t\ttplNow = append(tplNow, simontype.TargetPod{
\t\t\t\t\t\t\tTargetPodResource: simontype.PodResource{
\t\t\t\t\t\t\t\tMilliCpu:  pa.Spec.MilliCpu,
\t\t\t\t\t\t\t\tMilliGpu:  pa.Spec.MilliGpu,
\t\t\t\t\t\t\t\tGpuNumber: int(pa.Spec.NumGpu),
\t\t\t\t\t\t\t\tGpuType:   pa.Spec.GpuSpec,
\t\t\t\t\t\t\t},
\t\t\t\t\t\t\tPercentage: pa.Weight,
\t\t\t\t\t\t})
\t\t\t\t\t}
\t\t\t\t\tsim.typicalPods = tplNow
\t\t\t\t}
\t\t\t}
\t\t\tpodRes := utils.GetPodResource(pod)
\t\t\tsim.arrPodGpuMilli += podRes.TotalMilliGpu()
\t\t\tlog.Infof("[%d] attempt to create pod(%s)\\n", i, utils.GeneratePodKey(pod))
\t\t\tif unscheduledPod := sim.assumePod(pod); unscheduledPod != nil {
\t\t\t\tplacedByRearrange := false
\t\t\t\tif sim.rearrangeEng != nil {
\t\t\t\t\tvar xPct float64
\t\t\t\t\tif sim.nodeTotalMilliGpu > 0 {
\t\t\t\t\t\txPct = 100.0 * float64(sim.arrPodGpuMilli) / float64(sim.nodeTotalMilliGpu)
\t\t\t\t\t}
\t\t\t\t\tplacedByRearrange = sim.rearrangeEng.OnPodScheduleFailure(sim, i, pod, xPct, sim.fastTracker)
\t\t\t\t}
\t\t\t\tif !placedByRearrange {
\t\t\t\t\tlog.Infof("[%d] failed to schedule pod(%s): %s\\n", i, utils.GeneratePodKey(pod), utils.GetPodResource(pod).Repr())
\t\t\t\t\tfailedPods = append(failedPods, *unscheduledPod)
\t\t\t\t}
\t\t\t} else if sim.fastTracker != nil {
\t\t\t\tsim.fastTracker.OnPodScheduled(sim, pod)
\t\t\t}
\t\t} else {
\t\t\tlog.Infof("[%d] attempt to delete pod(%s)\\n", i, utils.GeneratePodKey(pod))
\t\t\tvar oldNodeName string
\t\t\tif sim.fastTracker != nil {
\t\t\t\tif liveP, _ := sim.client.CoreV1().Pods(pod.Namespace).Get(sim.ctx, pod.Name, metav1.GetOptions{}); liveP != nil {
\t\t\t\t\toldNodeName = liveP.Spec.NodeName
\t\t\t\t}
\t\t\t}
\t\t\tif err := sim.deletePod(pod); err != nil {
\t\t\t\tlog.Errorf("failed to delete pod(%s)\\n", utils.GeneratePodKey(pod))
\t\t\t} else if sim.fastTracker != nil && oldNodeName != "" {
\t\t\t\tsim.fastTracker.OnPodDeleted(sim, pod.Namespace, pod.Name, oldNodeName)
\t\t\t}
\t\t}
\t\tif sim.fastTracker != nil {
\t\t\tsim.fastTracker.EmitReport(sim)
\t\t} else {
\t\t\tsim.ClusterGpuFragReport()
\t\t}
\t}
\tif sim.cobasExtCfg != nil {
\t\tif len(sim.evalTypicalPods) > 0 {
\t\t\tsim.typicalPods = sim.evalTypicalPods
\t\t}
\t\t_ = WriteInvariantSummaryJSON(sim.cobasExtCfg.Instrumentation.InvariantJSONPath, sim, sim.cobasExtCfg, sim.priorMgr, sim.rearrangeEng, sim.fastTracker, podSeqHash, len(pods), len(failedPods))
\t\tif sim.priorMgr != nil {
\t\t\t_ = sim.priorMgr.Close()
\t\t\tsim.priorMgr = nil
\t\t}
\t\tif sim.rearrangeEng != nil {
\t\t\t_ = sim.rearrangeEng.Close()
\t\t\tsim.rearrangeEng = nil
\t\t}
\t\tsimonplugin.SetActiveCobasRuntime(nil, nil)
\t}
\treturn failedPods
}"""
    patch_file(sim / "pkg/simulator/simulator.go", old_sched, new_sched)

    # 6. scripts/generate_config_and_run.py
    patch_file(
        sim / "scripts/generate_config_and_run.py",
        '    "BestFitScore":       "BestFit",\n    "FGDScore":           "FGD",\n}',
        '    "BestFitScore":       "BestFit",\n    "FGDScore":           "FGD",\n    "CoBASScore":         "CoBAS",\n    "SynergyPropScore":   "SynergyProp",\n    "TetrisMemScore":     "TetrisMem",\n}',
    )
    patch_file(
        sim / "scripts/generate_config_and_run.py",
        'SCORE_PLUGINS_WITH_DIM_NORM_GPU_METHOD = [\n    "DotProductScore", # dot product\n    "FGDScore",        # FGD\n]',
        'SCORE_PLUGINS_WITH_DIM_NORM_GPU_METHOD = [\n    "DotProductScore", # dot product\n    "FGDScore",        # FGD\n    "CoBASScore",\n    "SynergyPropScore",\n    "TetrisMemScore",\n]',
    )
    patch_file(
        sim / "scripts/generate_config_and_run.py",
        'SCORE_PLUGINS_WITH_PRE_SCORE = [\n    "RandomScore",\n]',
        'SCORE_PLUGINS_WITH_PRE_SCORE = [\n    "RandomScore",\n    "CoBASScore",\n    "SynergyPropScore",\n    "TetrisMemScore",\n]',
    )
    patch_file(
        sim / "scripts/generate_config_and_run.py",
        '    parser.add_argument("-norm", "--norm-method", dest="norm_method", type=str, default="max", \n                            help="Norm method: node, pod, max, default: max")',
        '    parser.add_argument("-norm", "--norm-method", dest="norm_method", type=str, default="max", \n                            help="Norm method: node, pod, max, default: max")\n'
        '    parser.add_argument("--cobas-ext-config", dest="cobas_ext_config", type=str, default="", help="CoBAS extension config path")\n'
        '    parser.add_argument("--fastreport", dest="fastreport", action="store_true", default=False, help="Enable fast O(1) cluster frag report")\n'
        '    parser.add_argument("--record-decision-timing", dest="record_decision_timing", action="store_true", default=False, help="Record per-decision monotonic timing")',
    )
    patch_file(
        sim / "scripts/generate_config_and_run.py",
        "      preScore:\n        disabled:\n          - name: RandomScore",
        "      preScore:\n        disabled:\n          - name: RandomScore\n          - name: CoBASScore\n          - name: SynergyPropScore\n          - name: TetrisMemScore",
    )
    patch_file(
        sim / "scripts/generate_config_and_run.py",
        "          - name: BestFitScore\n          - name: FGDScore",
        "          - name: BestFitScore\n          - name: FGDScore\n          - name: CoBASScore\n          - name: SynergyPropScore\n          - name: TetrisMemScore",
    )
    patch_file(
        sim / "scripts/generate_config_and_run.py",
        '        command = \'./bin/simon apply --extended-resources "gpu" -f %s --default-scheduler-config %s\' % (cluster_file, scheduler_file)',
        '        command = \'./bin/simon apply --extended-resources "gpu" -f %s --default-scheduler-config %s\' % (cluster_file, scheduler_file)\n'
        '        if args.cobas_ext_config:\n'
        '            command += " --cobas-ext-config %s" % args.cobas_ext_config\n'
        '        if args.fastreport:\n'
        '            command += " --fastreport"\n'
        '        if args.record_decision_timing:\n'
        '            command += " --record-decision-timing"',
    )

    # 7. pkg/type/resource.go: avoid upstream panic when AllocateExclusiveGpuId is invoked during shared-card fallback
    patch_file(
        sim / "pkg/type/resource.go",
        '\tif podGpuReq > 0 {\n\t\tpanic("there is no enough exclusive gpu to serve pod, should not happen")\n\t}',
        '\tif podGpuReq > 0 {\n'
        '\t\tfor id, milliGpuLeft := range nodeRes.MilliGpuLeftList {\n'
        '\t\t\tif podGpuReq <= 0 {\n'
        '\t\t\t\tbreak\n'
        '\t\t\t}\n'
        '\t\t\tif milliGpuLeft < gpushareutils.MILLI && milliGpuLeft >= podRes.MilliGpu && podRes.MilliGpu > 0 {\n'
        '\t\t\t\tif gpuId == "" {\n'
        '\t\t\t\t\tgpuId = strconv.Itoa(id)\n'
        '\t\t\t\t} else {\n'
        '\t\t\t\t\tgpuId += fmt.Sprintf("%s%d", gpushareutils.DevIdSep, id)\n'
        '\t\t\t\t}\n'
        '\t\t\t\tpodGpuReq -= podRes.MilliGpu\n'
        '\t\t\t}\n'
        '\t\t}\n'
        '\t}',
    )
    print(f"Successfully patched upstream files in {sim}")


if __name__ == "__main__":
    main()
