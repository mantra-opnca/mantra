//! Project figures, plotsets and exports.

use super::*;

impl App {
    pub(super) fn recorder(&self) -> Recorder {
        self.fixed_recorder.clone().unwrap_or_else(|| Recorder {
            agent: Agent {
                frontend: "mantra-ui".into(),
                user: std::env::var("USER").ok().filter(|u| !u.is_empty()),
            },
            recorded_at: mantra_api::bundle::format_utc_rfc3339(std::time::SystemTime::now()),
        })
    }

    /// The project the figure commands read: the selected project run's, else `--project`.
    pub(super) fn figure_project(&self) -> Result<PathBuf, String> {
        if let Some(state) = &self.figures {
            return Ok(state.project.clone());
        }
        self.selected_entry()
            .and_then(|e| e.project_run())
            .map(|(p, _)| p.to_path_buf())
            .or_else(|| self.project.clone())
            .ok_or_else(|| "figures: open a project run or start with --project".into())
    }

    /// Shows the figure at `state.index`, reading its recorded specification.
    pub(super) fn show_figure(&mut self, mut state: FigureState) -> Result<String, String> {
        let store = Store::open(&state.project).map_err(|e| format!("figure: {e}"))?;
        let (label, id) = state
            .entries
            .get(state.index)
            .cloned()
            .ok_or("figure: nothing to show")?;
        let position = format!("{}/{}", state.index + 1, state.entries.len());
        let Some(id) = id else {
            state.figure = None;
            self.figures = Some(state);
            self.touch();
            return Ok(format!(
                "{label} ({position}) has no figure yet: `plotset render` draws it"
            ));
        };
        let manifest = store.figure(&id).map_err(|e| format!("figure: {e}"))?;
        let bytes = store
            .read_object(&manifest.spec)
            .map_err(|e| format!("figure: {e}"))?;
        let figure = plot::read_figure(&bytes, mantra_api::plot_render::SUPPORTED_CAPABILITIES)
            .map_err(|e| format!("figure: {e}"))?;
        let status = format!(
            "{label} ({position}): {} {}, {}",
            manifest.short_id(),
            manifest.lifecycle.word(),
            manifest.title
        );
        state.figure = Some((figure, manifest));
        self.figures = Some(state);
        self.touch();
        self.view = MainView::Figure;
        self.focus = Focus::Plot;
        self.plot_cursor = 0;
        Ok(status)
    }

    /// `plotset NAME`: a plotset's plots in turn, each as its current figure; `plotset NAME
    /// render` draws the plotset first, recording the figures that changed.
    pub(super) fn plotset_command(&mut self, argument: &str) -> Result<String, String> {
        let mut words = argument.split_whitespace();
        let name = words
            .next()
            .ok_or("plotset: name a plotset (an id or ref name)")?;
        let render = match words.next() {
            None => false,
            Some("render") => true,
            Some(other) => return Err(format!("plotset: `{other}` is not `render`")),
        };
        let project_dir = self.figure_project()?;
        let store = Store::open(&project_dir).map_err(|e| format!("plotset: {e}"))?;
        let id = store.resolve(name).map_err(|e| format!("plotset: {e}"))?;
        let plotset = store.plotset(&id).map_err(|e| format!("plotset: {e}"))?;
        let mut rendered = String::new();
        if render {
            let quiet = Quiet {
                warnings: std::cell::RefCell::new(Vec::new()),
            };
            let report = mantra_cli::figure_cli::render_plotset(
                &quiet,
                &store,
                &id,
                &mantra_cli::figure_cli::RenderOptions {
                    plots: Vec::new(),
                    theme_patches: Vec::new(),
                    export_dir: None,
                    force: false,
                    bindings: Default::default(),
                },
                &self.recorder(),
            )
            .map_err(|e| format!("plotset render: {e:#}"))?;
            rendered = format!(
                "; rendered: {} written, {} unchanged, {} failed",
                report.written, report.unchanged, report.failed
            );
        }
        let mut entries = Vec::new();
        for plot in &plotset.plots {
            let current = project::figures::current_figure(
                &store,
                &plotset.name,
                &plot.name,
                &Default::default(),
            )
            .map_err(|e| format!("plotset: {e}"))?;
            entries.push((plot.name.clone(), current.map(|f| f.figure_id)));
        }
        let status = self.show_figure(FigureState {
            project: project_dir,
            plotset: Some(plotset.name.clone()),
            entries,
            index: 0,
            figure: None,
        })?;
        Ok(format!("plotset {}{rendered}; {status}", plotset.name))
    }

    /// `figure ID`: one project figure by ref, id or short id; `figure next|prev` steps through
    /// an opened plotset.
    pub(super) fn figure_command(&mut self, argument: &str) -> Result<String, String> {
        match argument {
            "next" | "prev" | "previous" => {
                let mut state = self
                    .figures
                    .clone()
                    .ok_or("figure next: open a plotset first (`plotset NAME`)")?;
                let n = state.entries.len().max(1);
                state.index = if argument == "next" {
                    (state.index + 1) % n
                } else {
                    (state.index + n - 1) % n
                };
                self.show_figure(state)
            }
            "" => Err("figure: give a figure ref, id or short id, or next|prev".into()),
            text => {
                let project_dir = self.figure_project()?;
                let store = Store::open(&project_dir).map_err(|e| format!("figure: {e}"))?;
                let id = project::figures::resolve_figure(&store, text)
                    .map_err(|e| format!("figure: {e}"))?;
                let short = mantra_api::plot::short_figure_id(&id);
                self.show_figure(FigureState {
                    project: project_dir,
                    plotset: None,
                    entries: vec![(short, Some(id))],
                    index: 0,
                    figure: None,
                })
            }
        }
    }

    /// `export PATH` away from a project figure: the figure the plot shows, whole (every
    /// panel), drawn by `mantra plot render` run in process with its defaults. The workspace
    /// hands the command the builder's figure and draws nothing itself; a figure file is
    /// rendered from the file it was opened from.
    fn export_shown(&mut self, argument: &str) -> Result<String, String> {
        let path = expand_home(argument.trim());
        let format = match path.extension().and_then(|e| e.to_str()) {
            Some("svg") => "svg",
            Some("png") => "png",
            Some("html") => "html",
            _ => return Err("export: give a path ending in .svg, .png or .html".into()),
        };
        let figure = self.plot_figure().ok_or_else(|| {
            format!(
                "export: the {} view shows no figure (a project figure is exported from `figure ID` or `plotset NAME`)",
                self.view.word()
            )
        })?;
        let opened_from = self
            .selected_entry()
            .filter(|e| self.view == MainView::Document && e.figure().is_some())
            .map(|e| e.path().to_path_buf());
        let (spec, temporary) = match opened_from {
            Some(file) => (file, false),
            None => {
                let file = std::env::temp_dir().join(format!(
                    "mantra-ui-export-{}-{}.figure.json",
                    std::process::id(),
                    self.epoch()
                ));
                std::fs::write(&file, plot::to_json(&figure))
                    .map_err(|e| format!("export: write {}: {e}", file.display()))?;
                (file, true)
            }
        };
        let ran = crate::draft::run_cli(&[
            "plot".to_string(),
            "render".to_string(),
            spec.display().to_string(),
            "--format".to_string(),
            format.to_string(),
            "--output".to_string(),
            path.display().to_string(),
        ]);
        if temporary {
            let _ = std::fs::remove_file(&spec);
        }
        ran.map_err(|e| format!("export: {e}"))?;
        Ok(format!(
            "exported the {} figure to {} (`mantra plot render`, its defaults)",
            self.view.word(),
            path.display()
        ))
    }

    /// `export PATH`: the shown figure's recorded export in the format the extension names.
    pub(super) fn export_command(&mut self, argument: &str) -> Result<String, String> {
        if self.view != MainView::Figure {
            return self.export_shown(argument);
        }
        let (_, manifest) = self
            .figures
            .as_ref()
            .and_then(|f| f.figure.as_ref())
            .ok_or("export: show a project figure first (`figure ID` or `plotset NAME`)")?;
        let path = expand_home(argument.trim());
        let format = match path.extension().and_then(|e| e.to_str()) {
            Some("svg") => plot::RenderFormat::Svg,
            Some("png") => plot::RenderFormat::Png,
            Some("html") => plot::RenderFormat::Html,
            _ => return Err("export: give a path ending in .svg, .png or .html".into()),
        };
        let project_dir = self.figure_project()?;
        let store = Store::open(&project_dir).map_err(|e| format!("export: {e}"))?;
        let export = mantra_cli::figure_cli::export(&store, &manifest.figure_id, format, &path)
            .map_err(|e| format!("export: {e:#}"))?;
        Ok(format!(
            "exported {} to {} ({})",
            manifest.short_id(),
            path.display(),
            export.digest
        ))
    }
}
