use std::path::{Path, PathBuf};

use crate::test_support::TemporaryDirectory;
use crate::{CliDispatch, CompiledCliRun, dispatch_cli};

struct CliFixture {
    directory: TemporaryDirectory,
    bgen_path: PathBuf,
    sample_path: PathBuf,
    phenotype_path: PathBuf,
    prediction_list_path: PathBuf,
}

impl CliFixture {
    fn new(test_name: &str) -> Self {
        let directory = TemporaryDirectory::new(test_name);
        let bgen_path = directory.write("genotypes.bgen", "");
        let sample_path = directory.write("samples.sample", "");
        let phenotype_path = directory.write("phenotypes.tsv", "");
        let prediction_list_path = directory.write("pred.list", "");
        Self { directory, bgen_path, sample_path, phenotype_path, prediction_list_path }
    }

    fn valid_cli_arguments(&self, phenotype_names: &[&str], output_name: &str) -> Vec<String> {
        let mut arguments = vec![
            "regenie".to_string(),
            "--bgen".to_string(),
            path_text(&self.bgen_path).to_string(),
            "--sample".to_string(),
            path_text(&self.sample_path).to_string(),
            "--phenoFile".to_string(),
            path_text(&self.phenotype_path).to_string(),
            "--pred".to_string(),
            path_text(&self.prediction_list_path).to_string(),
            "--qt".to_string(),
            "--out".to_string(),
            path_text(&self.directory.path().join(output_name)).to_string(),
        ];
        for phenotype_name in phenotype_names {
            arguments.push("--phenoCol".to_string());
            arguments.push((*phenotype_name).to_string());
        }
        arguments
    }

    fn write_config(
        &self,
        file_name: &str,
        phenotype_names: &[&str],
        output_run_directory: &Path,
        extra_toml: &str,
    ) -> PathBuf {
        let phenotype_list =
            phenotype_names.iter().map(|phenotype_name| format!("\"{phenotype_name}\"")).collect::<Vec<_>>().join(", ");
        self.directory.write(
            file_name,
            &format!(
                "[input]\nbgen = \"{}\"\nsample = \"{}\"\npheno_file = \"{}\"\npheno_columns = [{phenotype_list}]\npred = \"{}\"\n\n[output]\nout = \"{}\"\noutput_run_directory = \"{}\"\n\n{extra_toml}",
                self.bgen_path.display(),
                self.sample_path.display(),
                self.phenotype_path.display(),
                self.prediction_list_path.display(),
                self.directory.path().join("prefix").display(),
                output_run_directory.display(),
            ),
        )
    }
}

fn path_text(path: &Path) -> &str {
    path.to_str().expect("temporary paths should be UTF-8")
}

fn one_compiled_run(arguments: &[String]) -> CompiledCliRun {
    match dispatch_cli(arguments) {
        CliDispatch::Runs(mut compiled_runs) if compiled_runs.len() == 1 => {
            compiled_runs.pop().expect("single-run dispatch should contain one compiled run")
        }
        dispatch => panic!("expected one compiled run, observed {dispatch:?}"),
    }
}

fn exit_dispatch(arguments: &[&str]) -> (i32, String, String) {
    let owned_arguments = arguments.iter().map(ToString::to_string).collect::<Vec<_>>();
    match dispatch_cli(&owned_arguments) {
        CliDispatch::Exit { exit_code, stdout, stderr } => (exit_code, stdout, stderr),
        dispatch @ CliDispatch::Runs(_) => panic!("expected exit dispatch, observed {dispatch:?}"),
    }
}

#[test]
fn cli_help_version_and_errors_use_current_dispatch_contract() {
    let (empty_code, empty_stdout, empty_stderr) = exit_dispatch(&[]);
    assert_eq!(empty_code, 2);
    assert!(empty_stdout.contains("Usage: g <COMMAND> [OPTIONS]"));
    assert!(empty_stderr.is_empty());

    let (help_code, help_stdout, help_stderr) = exit_dispatch(&["--help"]);
    assert_eq!(help_code, 0);
    assert!(help_stdout.contains("regenie"));
    assert!(help_stdout.contains("batch"));
    assert!(help_stdout.contains("--version"));
    assert!(help_stderr.is_empty());
    let (regenie_help_code, regenie_help, _) = exit_dispatch(&["regenie", "--help"]);
    assert_eq!(regenie_help_code, 0);
    assert!(regenie_help.contains("--phenoCol"));

    let (version_code, version_stdout, version_stderr) = exit_dispatch(&["--version"]);
    assert_eq!(version_code, 0);
    assert_eq!(version_stdout, format!("g {}\n", env!("CARGO_PKG_VERSION")));
    assert!(version_stderr.is_empty());
    assert_ne!(exit_dispatch(&["--version", "regenie"]).0, 0);
    let (unknown_code, unknown_stdout, unknown_stderr) = exit_dispatch(&["unknown"]);
    assert_eq!(unknown_code, 2);
    assert!(unknown_stdout.is_empty());
    assert_eq!(unknown_stderr, "No such command: unknown\n");
    let (parse_code, parse_stdout, parse_stderr) = exit_dispatch(&["regenie", "--unsupported"]);
    assert_eq!(parse_code, 1);
    assert!(parse_stdout.is_empty());
    assert!(parse_stderr.contains("unexpected argument '--unsupported'"));
}

#[test]
fn defaults_toml_and_cli_layers_follow_precedence() {
    let fixture = CliFixture::new("overlay");
    let toml_output_root = fixture.directory.path().join("toml-output-root");
    let config_path = fixture.write_config(
        "overlay.toml",
        &["toml-trait"],
        &toml_output_root,
        "writer_threads = 8\nresume = true\n\n[trait]\ntrait_type = \"binary\"\nbsize = 2048\n\n[compute]\ndevice = \"gpu\"\nmulti_phenotype_sample_mode = \"complete-case\"\nfirth_batch_size = 64\nfirth_candidate_capacity = 128\n\n[diagnostics]\ntelemetry = \"off\"\n",
    );
    let cli_output_prefix = fixture.directory.path().join("cli-output");
    let arguments = vec![
        "regenie".to_string(),
        "--config".to_string(),
        path_text(&config_path).to_string(),
        "--qt".to_string(),
        "--bsize".to_string(),
        "4096".to_string(),
        "--phenoCol".to_string(),
        "cli-a".to_string(),
        "--phenoCol".to_string(),
        "cli-b".to_string(),
        "--out".to_string(),
        path_text(&cli_output_prefix).to_string(),
    ];
    let compiled_run = one_compiled_run(&arguments);
    assert_eq!(compiled_run.run_plan.association_mode, g_plan::AssociationMode::Regenie2Linear);
    assert_eq!(compiled_run.run_plan.chunk_size, 4096);
    assert_eq!(compiled_run.run_plan.compute.device, g_plan::Device::Gpu);
    assert_eq!(
        compiled_run.run_plan.compute.multi_phenotype_sample_mode,
        g_plan::MultiPhenotypeSampleMode::CompleteCase
    );
    assert_eq!(compiled_run.run_plan.compute.kernels.firth.batch_size, 64);
    assert_eq!(compiled_run.run_plan.compute.kernels.firth.candidate_capacity, 128);
    assert_eq!(compiled_run.run_plan.output.writer_thread_count, 8);
    assert!(compiled_run.run_plan.output.resume);
    assert_eq!(compiled_run.run_plan.output.output_run_root, toml_output_root.display().to_string());
    assert!(compiled_run.effective_config_toml.contains(path_text(&cli_output_prefix)));
    assert_eq!(
        compiled_run.run_plan.phenotype_runs.iter().map(|run| run.phenotype_name.as_str()).collect::<Vec<_>>(),
        ["cli-a", "cli-b"]
    );
    assert!(compiled_run.effective_config_toml.contains("option-schema-version = 0"));
}

#[test]
fn cli_trait_flags_override_toml_trait_flags_and_types() {
    for trait_configuration in ["bt = true", "qt = true", "trait_type = \"binary\"", "trait_type = \"quantitative\""] {
        let fixture = CliFixture::new("trait-override");
        let config_path = fixture.write_config(
            "traits.toml",
            &["trait-a"],
            &fixture.directory.path().join("output"),
            &format!("[trait]\n{trait_configuration}\n"),
        );
        for cli_flag in ["--qt", "--bt"] {
            let arguments = vec![
                "regenie".to_string(),
                "--config".to_string(),
                path_text(&config_path).to_string(),
                cli_flag.to_string(),
            ];
            let compiled_run = one_compiled_run(&arguments);
            let expected_association_mode = if cli_flag == "--qt" {
                g_plan::AssociationMode::Regenie2Linear
            } else {
                g_plan::AssociationMode::Regenie2Binary
            };
            assert_eq!(
                compiled_run.run_plan.association_mode, expected_association_mode,
                "{cli_flag} must select the trait model over TOML {trait_configuration}"
            );
        }
    }
}

#[test]
fn toml_trait_flags_keep_precedence_over_trait_type() {
    for (trait_configuration, expected_association_mode) in [
        ("trait_type = \"binary\"\nqt = true", g_plan::AssociationMode::Regenie2Linear),
        ("trait_type = \"quantitative\"\nbt = true", g_plan::AssociationMode::Regenie2Binary),
        ("trait_type = \"binary\"\nqt = false\nbt = false", g_plan::AssociationMode::Regenie2Binary),
        ("trait_type = \"quantitative\"\nqt = false\nbt = false", g_plan::AssociationMode::Regenie2Linear),
    ] {
        let fixture = CliFixture::new("trait-type-precedence");
        let config_path = fixture.write_config(
            "traits.toml",
            &["trait-a"],
            &fixture.directory.path().join("output"),
            &format!("[trait]\n{trait_configuration}\n"),
        );
        let arguments = vec!["regenie".to_string(), "--config".to_string(), path_text(&config_path).to_string()];
        assert_eq!(
            one_compiled_run(&arguments).run_plan.association_mode,
            expected_association_mode,
            "trait resolution changed for {trait_configuration}"
        );
    }
}

#[test]
fn conflicting_trait_flags_are_rejected_in_each_explicit_layer() {
    let fixture = CliFixture::new("trait-conflict");
    let valid_config = fixture.write_config(
        "valid.toml",
        &["trait-a"],
        &fixture.directory.path().join("valid-output"),
        "[trait]\nbt = true\n",
    );
    let (exit_code, _, stderr) = exit_dispatch(&["regenie", "--config", path_text(&valid_config), "--qt", "--bt"]);
    assert_eq!(exit_code, 1);
    assert!(stderr.contains("--qt and --bt are mutually exclusive"));

    let conflicting_config = fixture.write_config(
        "conflicting.toml",
        &["trait-a"],
        &fixture.directory.path().join("conflicting-output"),
        "[trait]\nqt = true\nbt = true\n",
    );
    let (exit_code, _, stderr) = exit_dispatch(&["regenie", "--config", path_text(&conflicting_config), "--qt"]);
    assert_eq!(exit_code, 1);
    assert!(stderr.contains("--qt and --bt are mutually exclusive"));
}

#[test]
fn current_effective_toml_round_trips_with_schema_version_zero() {
    let fixture = CliFixture::new("effective-round-trip");
    let initial_arguments = fixture.valid_cli_arguments(&["trait-a"], "initial-output");
    let initial_run = one_compiled_run(&initial_arguments);
    assert!(initial_run.effective_config_toml.contains("option-schema-version = 0"));
    let effective_config_path = fixture.directory.write("effective.toml", &initial_run.effective_config_toml);
    let replay_arguments =
        vec!["regenie".to_string(), "--config".to_string(), path_text(&effective_config_path).to_string()];
    let replay_run = one_compiled_run(&replay_arguments);
    assert_eq!(replay_run.run_plan, initial_run.run_plan);

    let stale_metadata =
        initial_run.effective_config_toml.replace("option-schema-version = 0", "option-schema-version = 6");
    let stale_config_path = fixture.directory.write("stale-effective.toml", &stale_metadata);
    let (exit_code, _, stderr) = exit_dispatch(&["regenie", "--config", path_text(&stale_config_path)]);
    assert_eq!(exit_code, 1);
    assert!(stderr.contains("can only be used with --bt"));
}

#[test]
fn covariate_selection_is_validated_after_merging_toml_and_cli() {
    let fixture = CliFixture::new("covariates");
    let covariate_path = fixture.directory.write("covariates.tsv", "FID\tIID\tage\tsex\n");
    let arguments = fixture.valid_cli_arguments(&["trait-a"], "output");
    let intercept_only = one_compiled_run(&arguments);
    assert!(intercept_only.run_plan.input.covariate_path.is_none());
    assert!(intercept_only.run_plan.input.covariate_names.is_empty());

    let covariate_config = format!("[input]\ncovar_file = '{}'\n", covariate_path.display());
    let config_path = fixture.directory.write("covariates.toml", &covariate_config);
    for (option, path) in [("--covarFile", &covariate_path), ("--config", &config_path)] {
        let mut with_file = arguments.clone();
        with_file.extend([option.to_string(), path_text(path).to_string()]);
        match dispatch_cli(&with_file) {
            CliDispatch::Exit { exit_code: 1, stderr, .. } => {
                assert!(stderr.contains("--covarFile requires at least one --covarCol"));
            }
            dispatch => panic!("expected missing covariate selection error, observed {dispatch:?}"),
        }
        with_file.extend(["--covarCol", "age", "--covarCol", "sex"].map(str::to_string));
        let compiled_run = one_compiled_run(&with_file);
        assert_eq!(compiled_run.run_plan.input.covariate_names, ["age", "sex"]);
    }
    let mut without_file = arguments;
    without_file.extend(["--covarCol", "age"].map(str::to_string));
    match dispatch_cli(&without_file) {
        CliDispatch::Exit { exit_code: 1, stderr, .. } => assert!(stderr.contains("--covarCol requires --covarFile")),
        dispatch => panic!("expected missing covariate table error, observed {dispatch:?}"),
    }
}

#[test]
fn data_columns_must_be_distinct_and_exclude_sample_identifiers() {
    let fixture = CliFixture::new("data-columns");
    let covariate_path = fixture.directory.write("covariates.tsv", "FID\tIID\tage\n");
    for (phenotype, covariate, message) in [
        ("FID", "sex", "Sample identifier 'FID' cannot be selected as a phenotype"),
        ("trait-a", "IID", "Sample identifier 'IID' cannot be selected as a covariate"),
        ("trait-a", "age", "Duplicate covariate names are not allowed"),
    ] {
        let mut arguments = fixture.valid_cli_arguments(&[phenotype], "output");
        arguments.extend(
            ["--covarFile", path_text(&covariate_path), "--covarCol", "age", "--covarCol", covariate]
                .map(str::to_string),
        );
        match dispatch_cli(&arguments) {
            CliDispatch::Exit { exit_code: 1, stderr, .. } => assert!(stderr.contains(message), "{stderr}"),
            dispatch => panic!("expected invalid column selection, observed {dispatch:?}"),
        }
    }
}

#[test]
fn explicit_threshold_requires_firth_after_config_precedence() {
    let fixture = CliFixture::new("binary-threshold");
    let mut arguments = fixture.valid_cli_arguments(&["trait-a"], "output");
    arguments.retain(|argument| argument != "--qt");
    arguments.push("--bt".to_string());
    let score_only = one_compiled_run(&arguments);
    assert_eq!(score_only.run_plan.correction.method, g_plan::BinaryFallbackMethod::ScoreOnly);
    let effective = fixture.directory.write("score-only.toml", &score_only.effective_config_toml);
    let replay = ["regenie", "--config", path_text(&effective)].map(str::to_string);
    assert_eq!(one_compiled_run(&replay).run_plan, score_only.run_plan);

    let threshold_config = fixture.directory.write("threshold.toml", "[binary]\np_threshold = 0.01\n");
    for (option, value, expected) in
        [("--pThresh", "0.05", 0.05_f64), ("--config", path_text(&threshold_config), 0.01_f64)]
    {
        let mut with_threshold = arguments.clone();
        with_threshold.extend([option, value].map(str::to_string));
        match dispatch_cli(&with_threshold) {
            CliDispatch::Exit { exit_code: 1, stderr, .. } => {
                assert!(stderr.contains("--pThresh"));
                assert!(stderr.contains("requires --binary-fallback=firth_approximate"));
            }
            dispatch => panic!("expected score-only threshold error, observed {dispatch:?}"),
        }
        with_threshold.extend(["--binary-fallback", "firth_approximate"].map(str::to_string));
        let firth = one_compiled_run(&with_threshold);
        assert_eq!(firth.run_plan.correction.method, g_plan::BinaryFallbackMethod::FirthApproximate);
        assert_eq!(firth.run_plan.correction.p_threshold.get().to_bits(), expected.to_bits());
        let effective = fixture.directory.write("firth.toml", &firth.effective_config_toml);
        let replay = ["regenie", "--config", path_text(&effective)].map(str::to_string);
        assert_eq!(one_compiled_run(&replay).run_plan, firth.run_plan);
    }
}

#[test]
fn firth_threshold_preserves_adjacent_values_through_cli_toml_and_replay() {
    let fixture = CliFixture::new("firth-threshold-precision");
    let mut arguments = fixture.valid_cli_arguments(&["trait-a"], "output");
    arguments.retain(|argument| argument != "--qt");
    arguments.extend(["--bt", "--binary-fallback", "firth_approximate"].map(str::to_string));
    assert_eq!(one_compiled_run(&arguments).run_plan.correction.p_threshold.get().to_bits(), 0.05_f64.to_bits());

    for threshold in [
        0.05_f64.next_down(),
        0.05,
        0.05_f64.next_up(),
        5.0e-8_f64.next_down(),
        5.0e-8,
        5.0e-8_f64.next_up(),
        1.0e-100,
        1.0_f64.next_down(),
    ] {
        let literal = format!("{threshold:e}");
        let config = fixture.directory.write("threshold.toml", &format!("[binary]\np_threshold = {literal}\n"));
        for (option, value) in [("--pThresh", literal.as_str()), ("--config", path_text(&config))] {
            let mut with_threshold = arguments.clone();
            with_threshold.extend([option, value].map(str::to_string));
            let compiled = one_compiled_run(&with_threshold);
            assert_eq!(compiled.run_plan.correction.p_threshold.get().to_bits(), threshold.to_bits());
            let effective = fixture.directory.write("effective.toml", &compiled.effective_config_toml);
            let replay = ["regenie", "--config", path_text(&effective)].map(str::to_string);
            assert_eq!(one_compiled_run(&replay).run_plan, compiled.run_plan);
        }
    }
}

#[test]
fn firth_threshold_rejects_invalid_cli_and_toml_values() {
    let fixture = CliFixture::new("firth-threshold-invalid");
    let mut arguments = fixture.valid_cli_arguments(&["trait-a"], "output");
    arguments.retain(|argument| argument != "--qt");
    arguments.extend(["--bt", "--binary-fallback", "firth_approximate"].map(str::to_string));
    for literal in ["0.0", "1.0", "1.0000000000000002", "1e-400", "inf", "nan"] {
        let config = fixture.directory.write("threshold.toml", &format!("[binary]\np_threshold = {literal}\n"));
        for (option, value) in [("--pThresh", literal), ("--config", path_text(&config))] {
            let mut with_threshold = arguments.clone();
            with_threshold.extend([option, value].map(str::to_string));
            match dispatch_cli(&with_threshold) {
                CliDispatch::Exit { exit_code: 1, stderr, .. } => {
                    assert!(stderr.contains("p_threshold") || stderr.contains("--pThresh"), "{stderr}");
                }
                dispatch => panic!("expected invalid threshold {literal} via {option}, observed {dispatch:?}"),
            }
        }
    }
}

#[test]
fn configuration_validation_rejects_conflicts_duplicates_and_missing_paths() {
    let fixture = CliFixture::new("validation");
    let duplicate_arguments = fixture.valid_cli_arguments(&["trait-a", "trait-a"], "duplicate-output");
    let (duplicate_code, _, duplicate_stderr) = match dispatch_cli(&duplicate_arguments) {
        CliDispatch::Exit { exit_code, stdout, stderr } => (exit_code, stdout, stderr),
        dispatch @ CliDispatch::Runs(_) => panic!("expected duplicate-name error, observed {dispatch:?}"),
    };
    assert_eq!(duplicate_code, 1);
    assert!(duplicate_stderr.contains("Duplicate phenotype names"));

    let mut binary_only_arguments = fixture.valid_cli_arguments(&["trait-a"], "binary-only-output");
    binary_only_arguments.push("--pThresh".to_string());
    binary_only_arguments.push("0.01".to_string());
    let (_, _, binary_only_stderr) = match dispatch_cli(&binary_only_arguments) {
        CliDispatch::Exit { exit_code, stdout, stderr } => (exit_code, stdout, stderr),
        dispatch @ CliDispatch::Runs(_) => {
            panic!("expected quantitative binary-option error, observed {dispatch:?}")
        }
    };
    assert!(binary_only_stderr.contains("can only be used with --bt"));

    let missing_path_arguments = vec![
        "regenie".to_string(),
        "--bgen".to_string(),
        path_text(&fixture.directory.path().join("missing.bgen")).to_string(),
        "--sample".to_string(),
        path_text(&fixture.sample_path).to_string(),
        "--phenoFile".to_string(),
        path_text(&fixture.phenotype_path).to_string(),
        "--phenoCol".to_string(),
        "trait-a".to_string(),
        "--pred".to_string(),
        path_text(&fixture.prediction_list_path).to_string(),
        "--out".to_string(),
        path_text(&fixture.directory.path().join("missing-output")).to_string(),
    ];
    match dispatch_cli(&missing_path_arguments) {
        CliDispatch::Exit { exit_code: 1, stderr, .. } => assert!(stderr.contains("--bgen path does not exist")),
        dispatch => panic!("expected missing-path error, observed {dispatch:?}"),
    }
}

#[test]
fn run_plan_and_batch_dispatch_preserve_geometry_and_disjoint_outputs() {
    let fixture = CliFixture::new("plan-batch");
    let mut arguments = fixture.valid_cli_arguments(&["alpha", "Beta / gamma"], "plan-output");
    arguments.push("--bsize".to_string());
    arguments.push("8192".to_string());
    let compiled_run = one_compiled_run(&arguments);
    assert_eq!(compiled_run.run_plan.chunk_size, 8192);
    assert_eq!(compiled_run.run_plan.output.writer_thread_count, 4);
    assert_eq!(compiled_run.run_plan.compute.kernels.firth.batch_size, 512);
    assert_eq!(compiled_run.run_plan.compute.kernels.firth.candidate_capacity, 1024);
    assert_eq!(compiled_run.run_plan.phenotype_runs[0].output_directory_name, "trait_0001_alpha.regenie2_linear.run");
    assert_eq!(
        compiled_run.run_plan.phenotype_runs[1].output_directory_name,
        "trait_0002_Beta_gamma.regenie2_linear.run"
    );

    let first_config =
        fixture.write_config("first.toml", &["alpha"], &fixture.directory.path().join("batch-first"), "");
    let second_config =
        fixture.write_config("second.toml", &["beta"], &fixture.directory.path().join("batch-second"), "");
    let batch_arguments = vec![
        "batch".to_string(),
        "--config".to_string(),
        path_text(&first_config).to_string(),
        "--config".to_string(),
        path_text(&second_config).to_string(),
    ];
    match dispatch_cli(&batch_arguments) {
        CliDispatch::Runs(compiled_runs) => {
            assert_eq!(compiled_runs.len(), 2);
            assert_eq!(compiled_runs[0].run_plan.phenotype_runs[0].phenotype_name, "alpha");
            assert_eq!(compiled_runs[1].run_plan.phenotype_runs[0].phenotype_name, "beta");
        }
        dispatch @ CliDispatch::Exit { .. } => panic!("expected batch runs, observed {dispatch:?}"),
    }

    let nested_config =
        fixture.write_config("nested.toml", &["beta"], &fixture.directory.path().join("batch-first/nested"), "");
    let nested_arguments = vec![
        "batch".to_string(),
        "--config".to_string(),
        path_text(&first_config).to_string(),
        "--config".to_string(),
        path_text(&nested_config).to_string(),
    ];
    match dispatch_cli(&nested_arguments) {
        CliDispatch::Exit { exit_code: 1, stderr, .. } => {
            assert!(stderr.contains("equal or nested output run roots"));
        }
        dispatch => panic!("expected nested-output error, observed {dispatch:?}"),
    }
}

#[test]
fn phenotype_slugs_ending_in_run_keep_distinct_model_suffixes_after_truncation() {
    let fixture = CliFixture::new("model-suffix");
    let truncated = format!("{}.run", "a".repeat(76));
    let long_name = format!("{truncated}_discarded");
    for (flag, mode) in [("--qt", "regenie2_linear"), ("--bt", "regenie2_binary")] {
        let mut arguments = fixture.valid_cli_arguments(&["x.run", &long_name], "shared");
        arguments.retain(|argument| argument != "--qt");
        arguments.push(flag.to_string());
        let plan = one_compiled_run(&arguments).run_plan;
        assert_eq!(plan.output.output_run_root, path_text(&fixture.directory.path().join("shared.g")));
        assert_eq!(plan.phenotype_runs[0].output_directory_name, format!("trait_0001_x.run.{mode}.run"));
        assert_eq!(plan.phenotype_runs[1].output_directory_name, format!("trait_0002_{truncated}.{mode}.run"));
        assert_eq!(plan.phenotype_runs[1].phenotype_name, long_name);
    }
}

#[cfg(unix)]
#[test]
fn batch_output_roots_resolve_symlinks_before_parent_components() {
    let fixture = CliFixture::new("batch-symlink-parent");
    let actual_directory = fixture.directory.path().join("actual");
    std::fs::create_dir_all(actual_directory.join("child")).expect("symlink target should be created");
    let alias_path = fixture.directory.path().join("alias");
    std::os::unix::fs::symlink(actual_directory.join("child"), &alias_path).expect("symlink should be created");

    for (first_output_root, second_output_root, expect_collision) in [
        (actual_directory.join("output"), alias_path.join("../output"), true),
        (actual_directory.join("output"), alias_path.join("../output/nested"), true),
        (actual_directory.join("child/output"), alias_path.join("output"), true),
        (fixture.directory.path().join("output"), alias_path.join("../output"), false),
    ] {
        let first_config = fixture.write_config("first.toml", &["alpha"], &first_output_root, "");
        let second_config = fixture.write_config("second.toml", &["beta"], &second_output_root, "");
        for config_paths in [[&first_config, &second_config], [&second_config, &first_config]] {
            let arguments = vec![
                "batch".to_string(),
                "--config".to_string(),
                path_text(config_paths[0]).to_string(),
                "--config".to_string(),
                path_text(config_paths[1]).to_string(),
            ];
            match dispatch_cli(&arguments) {
                CliDispatch::Exit { exit_code: 1, stderr, .. } if expect_collision => {
                    assert!(stderr.contains("equal or nested output run roots"), "{stderr}");
                }
                CliDispatch::Runs(compiled_runs) if !expect_collision => assert_eq!(compiled_runs.len(), 2),
                dispatch => panic!(
                    "unexpected batch dispatch for {} and {} (collision = {expect_collision}): {dispatch:?}",
                    first_output_root.display(),
                    second_output_root.display(),
                ),
            }
        }
    }
}
