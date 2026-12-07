//! Data mode (docs/GUI.md §2 Data): open a DXchange file or another
//! beamline's scan, inspect its
//! metadata, browse projections, plot theta, and inspect raw sinograms.

use std::sync::Arc;
use std::sync::mpsc::Sender;

use rsplot::egui_wgpu::RenderState;
use rsplot::{CurveData, Frame, FrameLoader, ImageStack, ImageView, ItemHandle, Plot1D, egui};

use tomoxide::io::beamline::{FORMATS, Format, Given, Projections};

use crate::worker::{DatasetMeta, Job};

/// Projection-browser loader: frame `index` of the opened scan for a
/// `"path::index"` source, read through tomoxide's dtype-dispatching frame
/// read — real beamline stacks are usually `uint16`, which rsplot's
/// own loader rejects (it reads only 4/8-byte float datasets).
struct DxFrameLoader(Arc<Projections>);

impl FrameLoader for DxFrameLoader {
    fn load(&self, source: &str) -> Option<Frame> {
        let (_, index) = source.rsplit_once("::")?;
        let index = index.parse::<usize>().ok()?;
        let (ny, nx, data) = self.0.frame(index).ok()?;
        Some(Frame::new(
            nx as u32,
            ny as u32,
            data,
            Some(source.to_string()),
        ))
    }
}

pub struct DataView {
    path_input: String,
    /// The format to open the path as; empty ⇒ a DXchange file.
    format_name: String,
    /// The first and last projection's angles in degrees, as typed.
    first_deg: String,
    last_deg: String,
    /// What the opened scan's format was given beyond these (from a recipe),
    /// kept for the next open as that format.
    given: Given,
    /// Why the inputs above are not a format.
    format_error: Option<String>,
    meta: Option<Arc<DatasetMeta>>,
    /// Projection browser: lazy per-frame HDF5 loads on background threads.
    stack: ImageStack,
    theta_plot: Plot1D,
    theta_curve: Option<ItemHandle>,
    sino_plot: ImageView,
    /// Detector row selected by the slider.
    sino_row: usize,
    /// Row of an in-flight ReadSinogram job (one outstanding request at a
    /// time; re-issued when the slider moved past it — a natural debounce).
    sino_pending: Option<usize>,
    /// Row of the sinogram currently displayed.
    sino_shown: Option<usize>,
}

impl DataView {
    pub fn new(render_state: &RenderState) -> Self {
        let mut stack = ImageStack::new(render_state, 0);
        stack.set_n_prefetch(2);
        stack.set_table_visible(false);
        let mut theta_plot = Plot1D::new(render_state, 10);
        theta_plot.set_graph_title("theta");
        // An ImageView (not a bare Plot2D) so the crosshair readout can show the
        // pixel value under the cursor via value_changed() — the silx
        // PositionInfo "Data" column. Side histograms and the dedicated colorbar
        // are off so the inspector stays a plain image + readout (the aspect
        // ratio is freed too: sinograms are [nproj × nx], shown stretched).
        let mut sino_plot = ImageView::new(render_state, 20);
        sino_plot.set_side_histogram_displayed(false);
        sino_plot.set_show_colorbar(false);
        sino_plot.image_plot_mut().set_keep_data_aspect_ratio(false);
        sino_plot.image_plot_mut().set_graph_title("sinogram");
        // Empty the x,y position-info bar: ImageView appends it *after* the
        // image, so with it the widget's content is taller than the height it
        // was given. The sinogram lives in a resizable Panel::bottom, and an
        // egui panel stores its content rect as next frame's size — so that
        // mismatch forms a size<->content feedback loop that collapses (or
        // grows) the panel. Emptied, the image fills exactly the available
        // height; value_readout below already reports col, row, value.
        *sino_plot.position_info_mut() = rsplot::PositionInfo::new(Vec::new());
        DataView {
            path_input: String::new(),
            format_name: String::new(),
            first_deg: String::new(),
            last_deg: String::new(),
            given: Given::default(),
            format_error: None,
            meta: None,
            stack,
            theta_plot,
            theta_curve: None,
            sino_plot,
            sino_row: 0,
            sino_pending: None,
            sino_shown: None,
        }
    }

    /// The format the inputs name; `None` ⇒ a DXchange file.
    fn format(&self) -> Result<Option<Format>, String> {
        if self.format_name.is_empty() {
            return Ok(None);
        }
        let deg = |typed: &str, what: &str| match typed.trim() {
            "" => Ok(None),
            typed => typed
                .parse::<f64>()
                .map(Some)
                .map_err(|_| format!("{what} angle {typed:?} is not a number of degrees")),
        };
        Ok(Some(Format {
            name: self.format_name.clone(),
            given: self.given.clone(),
            first_deg: deg(&self.first_deg, "first")?,
            last_deg: deg(&self.last_deg, "last")?,
        }))
    }

    /// Route a finished open here (from the app's event loop).
    pub fn on_dataset(&mut self, meta: Arc<DatasetMeta>) {
        self.path_input = meta.path.display().to_string();
        let format = meta.format.as_ref();
        self.format_name = format.map(|f| f.name.clone()).unwrap_or_default();
        let typed = |deg: Option<f64>| deg.map(|d| d.to_string()).unwrap_or_default();
        self.first_deg = typed(format.and_then(|f| f.first_deg));
        self.last_deg = typed(format.and_then(|f| f.last_deg));
        self.given = format.map(|f| f.given.clone()).unwrap_or_default();
        self.format_error = None;
        // Projection browser sources: one frame per angle.
        self.stack
            .set_loader(Arc::new(DxFrameLoader(meta.projections.clone())));
        let sources: Vec<String> = (0..meta.nproj)
            .map(|i| format!("{}::{i}", meta.path.display()))
            .collect();
        self.stack.set_sources(sources);
        // Raw-count display range from frame 0 (the stack has no autoscale).
        self.stack.set_colormap(rsplot::Colormap::viridis(
            meta.data_range.0 as f64,
            meta.data_range.1 as f64,
        ));
        // Theta curve in degrees over the projection index.
        let x: Vec<f64> = (0..meta.theta.len()).map(|i| i as f64).collect();
        let y: Vec<f64> = meta
            .theta
            .iter()
            .map(|&r| (r as f64).to_degrees())
            .collect();
        let color = egui::Color32::LIGHT_BLUE;
        match self.theta_curve {
            Some(h) => {
                self.theta_plot
                    .update_curve_data(h, &CurveData::new(x, y, color));
            }
            None => {
                self.theta_curve =
                    Some(
                        self.theta_plot
                            .add_curve_with_legend(&x, &y, color, "theta (deg)"),
                    );
            }
        }
        // Fresh dataset: reset the sinogram inspector to the mid row.
        self.sino_row = meta.nz / 2;
        self.sino_pending = None;
        self.sino_shown = None;
        self.meta = Some(meta);
    }

    /// Route a finished sinogram read here (from the app's event loop).
    pub fn on_sinogram(&mut self, row: usize, nproj: usize, nx: usize, data: &[f32]) {
        self.sino_pending = None;
        self.sino_shown = Some(row);
        let cmap = super::autoscale_viridis(data);
        let _ = self
            .sino_plot
            .set_image(nx as u32, nproj as u32, data, cmap);
        self.sino_plot
            .image_plot_mut()
            .set_graph_title(format!("sinogram — row {row}"));
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, jobs: &Sender<Job>) {
        // One outstanding sinogram request at a time; catch up when idle.
        if self.meta.is_some()
            && self.sino_pending.is_none()
            && self.sino_shown != Some(self.sino_row)
            && jobs.send(Job::ReadSinogram { row: self.sino_row }).is_ok()
        {
            self.sino_pending = Some(self.sino_row);
        }

        ui.horizontal(|ui| {
            let mut open = false;
            if ui.button("Open…").clicked() {
                // Another beamline's scan may be a file of any extension, a
                // folder, or a file-name prefix (typed into the path).
                let dialog = match self.format_name.is_empty() {
                    true => rfd::FileDialog::new().add_filter("HDF5", &["h5", "hdf5"]),
                    false => rfd::FileDialog::new(),
                };
                if let Some(path) = dialog.pick_file() {
                    self.path_input = path.display().to_string();
                    open = true;
                }
            }
            egui::ComboBox::from_id_salt("data_format")
                .selected_text(match self.format_name.as_str() {
                    "" => "DXchange",
                    name => name,
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.format_name, String::new(), "DXchange");
                    for name in FORMATS {
                        ui.selectable_value(&mut self.format_name, name.to_string(), name);
                    }
                })
                .response
                .on_hover_text("how the scan is laid out (the beamline's format)");
            let mut entered = false;
            if !self.format_name.is_empty() {
                for (deg, hint) in [
                    (&mut self.first_deg, "first °"),
                    (&mut self.last_deg, "last °"),
                ] {
                    let resp = ui
                        .add(
                            egui::TextEdit::singleline(deg)
                                .hint_text(hint)
                                .desired_width(56.0),
                        )
                        .on_hover_text("for a format whose files state no angles");
                    entered |= resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                }
            }
            let resp = ui.add(
                egui::TextEdit::singleline(&mut self.path_input)
                    .hint_text("path/to/dxchange.h5, or the format's file, folder or prefix")
                    .desired_width(f32::INFINITY),
            );
            entered |= resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if open || entered {
                match self.format() {
                    Ok(format) => {
                        self.format_error = None;
                        let _ = jobs.send(Job::OpenDataset(self.path_input.clone().into(), format));
                    }
                    Err(e) => self.format_error = Some(e),
                }
            }
        });
        if let Some(e) = &self.format_error {
            ui.colored_label(ui.visuals().error_fg_color, e);
        }
        ui.separator();

        let Some(meta) = self.meta.clone() else {
            ui.label("Open a DXchange HDF5 file to browse projections, theta, and sinograms.");
            return;
        };

        egui::Panel::left("data_side")
            .resizable(true)
            .default_size(360.0)
            .show_inside(ui, |ui| {
                ui.heading("Dataset");
                egui::Grid::new("data_meta_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.label("file");
                        ui.monospace(
                            meta.path
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default(),
                        );
                        ui.end_row();
                        ui.label("projections");
                        ui.monospace(meta.nproj.to_string());
                        ui.end_row();
                        ui.label("rows (nz)");
                        ui.monospace(meta.nz.to_string());
                        ui.end_row();
                        ui.label("columns (nx)");
                        ui.monospace(meta.nx.to_string());
                        ui.end_row();
                        ui.label("flat / dark");
                        ui.monospace(format!("{} / {}", meta.nflat, meta.ndark));
                        ui.end_row();
                        if let (Some(first), Some(last)) = (meta.theta.first(), meta.theta.last()) {
                            ui.label("theta range");
                            ui.monospace(format!(
                                "{:.2}° … {:.2}°",
                                (*first as f64).to_degrees(),
                                (*last as f64).to_degrees()
                            ));
                            ui.end_row();
                        }
                    });
                ui.separator();
                // Plot controls (zoom, invert, log, grid, save/copy) — the
                // buttons self-apply to the plot.
                let _ = self.theta_plot.show_toolbar(ui);
                self.theta_plot.show(ui);
            });

        // Resizable: the sinogram content is built to consume exactly the
        // available height (empty position-info bar in `new`; readout pinned to
        // the bottom in show_image_view_with_value), so content == available and
        // the panel's content-driven size is a stable fixed point at whatever
        // height the user drags to — no collapse, no push.
        egui::Panel::bottom("data_sino")
            .resizable(true)
            .default_size(320.0)
            .show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("detector row");
                    ui.add(egui::Slider::new(
                        &mut self.sino_row,
                        0..=meta.nz.saturating_sub(1),
                    ));
                    if self.sino_pending.is_some() {
                        ui.spinner();
                    }
                });
                // ImageView toolbar: plot controls + interp/agg/alpha/colorbar/
                // profile/mask buttons (fixed height, so the exact-height
                // readout layout below stays a stable fixed point).
                self.sino_plot.show_toolbar(ui);
                super::show_image_view_with_value(ui, &mut self.sino_plot);
            });

        // Remaining central space: the projection browser.
        self.stack.ui(ui);
    }
}
