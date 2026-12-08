# CPU CI evidence

Commit dfef6fc95832e42fa7f0052a6e7f966a976e9c2a passed GitHub Actions run 48012152413 (job 147292413789). Compilation and metric segments, persistent checkpoints, process watchdog unit suites passed. This is CPU evidence, not remote GPU publication validation.

2026-12-08T07:37:22.4517558Z test_corruption_never_acknowledges (test_metric_segments.SegmentTests.test_corruption_never_acknowledges) ... ok
2026-12-08T07:37:22.4519140Z test_gap_and_duplicate_rejected (test_metric_segments.SegmentTests.test_gap_and_duplicate_rejected) ... ok
2026-12-08T07:37:22.4521933Z test_nonfinite_rejected (test_metric_segments.SegmentTests.test_nonfinite_rejected) ... ok
2026-12-08T07:37:22.4529715Z test_resume_rejects_metrics_value_mismatch (test_metric_segments.SegmentTests.test_resume_rejects_metrics_value_mismatch) ... ok
2026-12-08T07:37:22.4542435Z test_two_intervals_and_resume (test_metric_segments.SegmentTests.test_two_intervals_and_resume) ... ok
2026-12-08T07:37:22.4543638Z Ran 5 tests in 0.004s
2026-12-08T07:37:24.1072769Z test_corrupt_latest_falls_back_without_losing_previous (test_persistent_checkpoint.PersistentCheckpointTests.test_corrupt_latest_falls_back_without_losing_previous) ... ok
2026-12-08T07:37:24.3383723Z test_fallback_can_continue_checkpoint_chain (test_persistent_checkpoint.PersistentCheckpointTests.test_fallback_can_continue_checkpoint_chain) ... ok
2026-12-08T07:37:24.3385549Z test_incomplete_state_is_rejected (test_persistent_checkpoint.PersistentCheckpointTests.test_incomplete_state_is_rejected) ... ok
2026-12-08T07:37:24.3476839Z test_prune_retains_two_manifest_generations (test_persistent_checkpoint.PersistentCheckpointTests.test_prune_retains_two_manifest_generations) ... ok
2026-12-08T07:37:24.3554911Z test_publish_snapshot_contains_two_verified_generations (test_persistent_checkpoint.PersistentCheckpointTests.test_publish_snapshot_contains_two_verified_generations) ... ok
2026-12-08T07:37:24.3613900Z test_two_generations_are_immutable_and_loadable (test_persistent_checkpoint.PersistentCheckpointTests.test_two_generations_are_immutable_and_loadable) ... ok
2026-12-08T07:37:24.3615205Z Ran 6 tests in 0.602s
2026-12-08T07:37:26.2275414Z test_completed_but_hanging_process_fails (test_process_watchdog.WatchdogTests.test_completed_but_hanging_process_fails) ... ok
2026-12-08T07:37:26.4786657Z test_nonzero_exit_fails (test_process_watchdog.WatchdogTests.test_nonzero_exit_fails) ... ok
2026-12-08T07:37:26.7298449Z test_success_and_metrics_not_retained (test_process_watchdog.WatchdogTests.test_success_and_metrics_not_retained) ... ok
2026-12-08T07:37:26.7299590Z Ran 3 tests in 1.255s
