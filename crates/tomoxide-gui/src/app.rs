//! Application shell: left mode rail, per-mode central panel, session log
//! pane, status bar (docs/GUI.md §2).

use rsplot::egui;

/// The six workflow modes on the rail. Order = top-to-bottom rail order =
/// the operator's usual left-to-right workflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Open a dataset, inspect projections/theta/sinograms.
    Data,
    /// Single-slice parameter tuning loop with A/B compare.
    Tune,
    /// Rotation-axis finding: auto methods + fine tweak.
    Center,
    /// Full-volume reconstruction (subprocess) — M2.
    Run,
    /// Browse reconstruction results — M2.
    Output,
    /// Per-voxel XANES peak-energy chemical mapping — M4.
    Xanes,
    /// Live streaming reconstruction (EPICS PVA) — M3.
    Live,
}

impl Mode {
    const ALL: [Mode; 7] = [
        Mode::Data,
        Mode::Tune,
        Mode::Center,
        Mode::Run,
        Mode::Output,
        Mode::Xanes,
        Mode::Live,
    ];

    fn label(self) -> &'static str {
        match self {
            Mode::Data => "Data",
            Mode::Tune => "Tune",
            Mode::Center => "Center",
            Mode::Run => "Run",
            Mode::Output => "Output",
            Mode::Xanes => "XANES",
            Mode::Live => "Live",
        }
    }

    /// Parse a `--mode` command-line value.
    pub fn from_name(name: &str) -> Option<Mode> {
        Mode::ALL
            .into_iter()
            .find(|m| m.label().eq_ignore_ascii_case(name))
    }
}

/// One session-log line with its wall-clock timestamp.
struct LogLine {
    at: std::time::SystemTime,
    text: String,
}

/// Append-only session log shown in the bottom pane.
#[derive(Default)]
pub struct SessionLog {
    lines: Vec<LogLine>,
}

impl SessionLog {
    pub fn push(&mut self, text: impl Into<String>) {
        self.lines.push(LogLine {
            at: std::time::SystemTime::now(),
            text: text.into(),
        });
    }
}

pub struct App {
    mode: Mode,
    log: SessionLog,
    log_open: bool,
    worker: crate::worker::Worker,
    /// Backend name reported by the worker's Engine (`cpu`/`cuda`/…).
    backend: Option<String>,
    meta: Option<std::sync::Arc<crate::worker::DatasetMeta>>,
    data: crate::views::data::DataView,
    tune: crate::views::tune::TuneView,
    center: crate::views::center::CenterView,
    lamino: crate::views::lamino::LaminoView,
    /// Which estimator family the Center screen offers. Not a display option:
    /// under a laminographic tilt the axis leans along the beam, so 0°/180° is
    /// not a mirror of the object and every parallel-beam center finder loses
    /// the symmetry it assumes. The toggle picks the family valid for the beam.
    lamino_beam: bool,
    run: crate::views::run::RunView,
    output: crate::views::output::OutputView,
    xanes: crate::views::xanes::XanesView,
    live: crate::views::live::LiveView,
}

impl App {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        open: Option<std::path::PathBuf>,
        start_mode: Option<Mode>,
    ) -> Self {
        // Every rsplot widget constructor needs this; fail loudly at startup
        // rather than per-view if the renderer is misconfigured.
        let render_state = cc
            .wgpu_render_state
            .as_ref()
            .expect("eframe must use the wgpu renderer (NativeOptions.renderer = Wgpu)");
        let mut log = SessionLog::default();
        log.push(format!("tomoxide-gui {}", env!("CARGO_PKG_VERSION")));
        let worker = crate::worker::Worker::spawn(cc.egui_ctx.clone());
        if let Some(path) = open {
            log.push(format!("opening {} (command line)", path.display()));
            let _ = worker
                .jobs
                .send(crate::worker::Job::OpenDataset(path, None));
        }
        App {
            mode: start_mode.unwrap_or(Mode::Data),
            log,
            log_open: true,
            worker,
            backend: None,
            meta: None,
            data: crate::views::data::DataView::new(render_state),
            tune: crate::views::tune::TuneView::new(render_state),
            center: crate::views::center::CenterView::new(render_state),
            lamino: crate::views::lamino::LaminoView::new(render_state),
            lamino_beam: false,
            run: crate::views::run::RunView::new(render_state),
            output: crate::views::output::OutputView::new(render_state),
            xanes: crate::views::xanes::XanesView::new(render_state),
            live: crate::views::live::LiveView::new(render_state),
        }
    }

    /// Drain worker events and route them to the log / owning view.
    fn handle_events(&mut self) {
        use crate::worker::Event;
        let events: Vec<Event> = self.worker.events.try_iter().collect();
        for event in events {
            match event {
                Event::BackendReady(name) => {
                    self.log.push(format!("backend: {name}"));
                    self.backend = Some(name);
                }
                Event::DatasetOpened(meta) => {
                    self.log.push(format!(
                        "opened {} — {}×{}×{} (proj×rows×cols), {} flat / {} dark",
                        meta.path.display(),
                        meta.nproj,
                        meta.nz,
                        meta.nx,
                        meta.nflat,
                        meta.ndark
                    ));
                    self.tune.on_dataset(&meta);
                    self.center.on_dataset(&meta);
                    self.lamino.on_dataset(&meta);
                    self.run.on_dataset(&meta);
                    self.meta = Some(meta.clone());
                    self.data.on_dataset(meta);
                }
                Event::Sinogram {
                    row,
                    nproj,
                    nx,
                    data,
                } => self.data.on_sinogram(row, nproj, nx, &data),
                Event::Preview {
                    generation,
                    slice,
                    ny,
                    nx,
                    data,
                    millis,
                } => {
                    self.log.push(format!("preview slice {slice}: {millis} ms"));
                    self.tune.on_preview(generation, ny, nx, data, millis);
                }
                Event::CenterFound {
                    method,
                    center,
                    millis,
                } => {
                    self.log.push(format!(
                        "center ({}): {center:.3} — {millis} ms",
                        method.label()
                    ));
                    self.center.on_center(method, center, millis);
                }
                Event::CenterSweep {
                    centers,
                    ny,
                    nx,
                    frames,
                    millis,
                } => {
                    self.log.push(format!(
                        "center sweep: {} candidates — {millis} ms",
                        centers.len()
                    ));
                    self.center.on_sweep(centers, ny, nx, &frames);
                }
                Event::LambdaSweep {
                    lambdas,
                    ny,
                    nx,
                    frames,
                    residual,
                    roughness,
                    millis,
                } => {
                    self.log
                        .push(format!("λ sweep: {} values — {millis} ms", lambdas.len()));
                    self.tune
                        .on_lambda_sweep(lambdas, ny, nx, &frames, residual, roughness);
                }
                Event::LaminoRings {
                    ring,
                    ny,
                    nx,
                    mean,
                    bytes,
                    millis,
                } => {
                    self.log.push(format!(
                        "rings: centre {:.2}, prominence {:.2} — {} — {millis} ms",
                        ring.center,
                        ring.prominence,
                        if ring.trustworthy {
                            "closed concentric rings"
                        } else {
                            "NOT trustworthy: no bullseye, likely mis-aligned at acquisition"
                        }
                    ));
                    self.lamino.on_rings(ring, ny, nx, &mean, bytes);
                }
                Event::LaminoCenterSweep {
                    centers,
                    ny,
                    nx,
                    frames,
                    focus,
                    slice,
                    scored: (lo, hi),
                    millis,
                } => {
                    self.log.push(format!(
                        "lamino centre sweep: {} candidates scored on slices {lo}..={hi} — {millis} ms",
                        centers.len()
                    ));
                    self.lamino
                        .on_center_sweep(centers, ny, nx, &frames, focus, slice);
                }
                Event::LaminoCenterSweepCancelled { millis } => {
                    self.log
                        .push(format!("lamino centre sweep cancelled — {millis} ms"));
                    self.lamino.on_center_cancelled();
                }
                Event::LaminoTilt {
                    score,
                    layer_z,
                    layer,
                    done,
                    total,
                } => {
                    let scored = match score.band {
                        Some((lo, hi)) => format!(", band {lo}..{hi}"),
                        None => String::new(),
                    };
                    self.log.push(format!(
                        "tilt {:.2}°: focus {:.4e}, peak slice {} of {}{scored} ({done}/{total})",
                        score.tilt_deg, score.focus, score.z_peak, score.depth
                    ));
                    self.lamino.on_tilt(score, layer_z, layer, done, total);
                }
                Event::LaminoTiltDone { cancelled, millis } => {
                    self.log.push(format!(
                        "tilt scan {} — {millis} ms",
                        if cancelled { "cancelled" } else { "finished" }
                    ));
                    self.lamino.on_tilt_done(cancelled);
                }
                Event::JobFailed { what, error } => {
                    self.log.push(format!("FAILED {what}: {error}"));
                    if what.starts_with("preview") {
                        self.tune.on_preview_failed();
                    }
                    if what.starts_with("lambda") {
                        self.tune.on_lambda_failed();
                    }
                    if what.starts_with("center") {
                        self.center.on_failed();
                    }
                    if what.starts_with("lamino") {
                        self.lamino.on_failed();
                    }
                }
            }
        }
    }

    fn mode_rail(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        for mode in Mode::ALL {
            let selected = self.mode == mode;
            if ui
                .selectable_label(selected, egui::RichText::new(mode.label()).size(15.0))
                .clicked()
            {
                self.mode = mode;
            }
        }
    }

    /// Save the current parameters as a recipe TOML (= CLI config + `[gui]`).
    fn save_recipe(&mut self, path: &std::path::Path) {
        let mut recipe = crate::project::Recipe::default();
        if let Some(meta) = &self.meta {
            recipe.config.file_name = meta.path.display().to_string();
            recipe.config.set_format(meta.format.as_ref());
        }
        if let Err(e) = self.tune.write_config(&mut recipe.config) {
            self.log.push(format!("recipe not saved: {e}"));
            return;
        }
        recipe.gui.slice = self.tune.slice;
        match recipe.save(path) {
            Ok(()) => self.log.push(format!("recipe saved: {}", path.display())),
            Err(e) => self
                .log
                .push(format!("FAILED recipe save {}: {e}", path.display())),
        }
    }

    /// Load a recipe (or plain CLI config) and apply it to the Tune screen;
    /// opens the recipe's dataset when it names a different file.
    fn load_recipe(&mut self, path: &std::path::Path) {
        let recipe = match crate::project::Recipe::load(path) {
            Ok(r) => r,
            Err(e) => {
                self.log
                    .push(format!("FAILED recipe load {}: {e}", path.display()));
                return;
            }
        };
        self.tune.apply_config(&recipe.config);
        self.tune.slice = recipe.gui.slice;
        self.log.push(format!("recipe loaded: {}", path.display()));
        let format = match recipe.config.format() {
            Ok(format) => format,
            Err(e) => {
                self.log.push(format!("FAILED recipe input: {e}"));
                return;
            }
        };
        if !recipe.config.file_name.is_empty()
            && self.meta.as_ref().is_none_or(|m| {
                m.path.display().to_string() != recipe.config.file_name || m.format != format
            })
        {
            let _ = self.worker.jobs.send(crate::worker::Job::OpenDataset(
                std::path::PathBuf::from(&recipe.config.file_name),
                format,
            ));
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let mut save_to: Option<std::path::PathBuf> = None;
        let mut load_from: Option<std::path::PathBuf> = None;
        ui.horizontal(|ui| {
            ui.label(format!("mode: {}", self.mode.label()));
            ui.separator();
            ui.label(format!(
                "backend: {}",
                self.backend.as_deref().unwrap_or("starting…")
            ));
            ui.separator();
            ui.label(
                self.meta
                    .as_ref()
                    .map(|m| m.path.display().to_string())
                    .unwrap_or_else(|| "no dataset".into()),
            );
            ui.separator();
            if ui
                .button("save recipe")
                .on_hover_text("write the current parameters as a CLI-compatible config TOML")
                .clicked()
            {
                save_to = rfd::FileDialog::new()
                    .add_filter("TOML", &["toml"])
                    .set_file_name("recipe.toml")
                    .save_file();
            }
            if ui
                .button("load recipe")
                .on_hover_text("apply a recipe / CLI config TOML to the Tune screen")
                .clicked()
            {
                load_from = rfd::FileDialog::new()
                    .add_filter("TOML", &["toml"])
                    .pick_file();
            }
            ui.separator();
            ui.toggle_value(&mut self.log_open, "log");
        });
        if let Some(path) = save_to {
            self.save_recipe(&path);
        }
        if let Some(path) = load_from {
            self.load_recipe(&path);
        }
    }

    fn log_pane(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for line in &self.log.lines {
                    let t = line
                        .at
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| {
                            let s = d.as_secs();
                            format!("{:02}:{:02}:{:02}", (s / 3600) % 24, (s / 60) % 60, s % 60)
                        })
                        .unwrap_or_default();
                    ui.monospace(format!("[{t}] {}", line.text));
                }
            });
    }

    fn central(&mut self, ui: &mut egui::Ui) {
        match self.mode {
            Mode::Data => self.data.ui(ui, &self.worker.jobs),
            Mode::Tune => {
                let mut msgs = Vec::new();
                self.tune
                    .ui(ui, &self.worker.jobs, self.meta.as_ref(), &mut msgs);
                for m in msgs {
                    self.log.push(m);
                }
            }
            Mode::Center => {
                ui.horizontal(|ui| {
                    ui.label("Beam:");
                    ui.selectable_value(&mut self.lamino_beam, false, "Parallel")
                        .on_hover_text("Vo / entropy / phase-correlation + the sweep montage.");
                    ui.selectable_value(&mut self.lamino_beam, true, "Laminography")
                        .on_hover_text(
                            "Rings → centre → tilt. The estimators on the left assume 0°/180°                              is a mirror of the object; a laminographic tilt breaks that, so                              they do not apply here.",
                        );
                });
                ui.separator();
                if self.lamino_beam {
                    self.lamino.ui(ui, &self.worker.jobs, self.meta.as_ref());
                    if let Some(c) = self.lamino.take_accepted() {
                        self.tune.center = c;
                        self.tune.center_auto = false;
                        self.log.push(format!("center {c:.3} → Tune"));
                    }
                } else {
                    self.center.ui(ui, &self.worker.jobs, self.meta.as_ref());
                    if let Some(c) = self.center.take_accepted() {
                        self.tune.center = c;
                        self.tune.center_auto = false;
                        self.log.push(format!("center {c:.3} → Tune"));
                    }
                }
            }
            Mode::Run => {
                let mut msgs = Vec::new();
                self.run.ui(ui, &self.tune, self.meta.as_ref(), &mut msgs);
                for m in msgs {
                    self.log.push(m);
                }
            }
            Mode::Output => {
                let mut msgs = Vec::new();
                self.output.ui(ui, self.run.completed_output(), &mut msgs);
                for m in msgs {
                    self.log.push(m);
                }
            }
            Mode::Xanes => {
                let mut msgs = Vec::new();
                self.xanes.ui(ui, &mut msgs);
                for m in msgs {
                    self.log.push(m);
                }
            }
            Mode::Live => {
                let mut msgs = Vec::new();
                self.live.ui(ui, &mut msgs);
                for m in msgs {
                    self.log.push(m);
                }
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.handle_events();
        egui::Panel::left("mode_rail")
            .resizable(false)
            .default_size(84.0)
            .show_inside(ui, |ui| self.mode_rail(ui));
        egui::Panel::bottom("status_bar").show_inside(ui, |ui| self.status_bar(ui));
        if self.log_open {
            egui::Panel::bottom("session_log")
                .resizable(true)
                .default_size(120.0)
                .show_inside(ui, |ui| self.log_pane(ui));
        }
        egui::CentralPanel::default().show_inside(ui, |ui| self.central(ui));
    }
}
