use anyhow::Result;
use candle_core::Var;
use candle_nn::VarMap;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
use tracing::info;

const DEFAULT_RETENTION: usize = 3;
const CHECKPOINT_EXTENSION: &str = ".safetensors";

/// Returns VarMap variables sorted by name for deterministic ordering.
///
/// `VarMap::all_vars()` iterates over an internal HashMap whose order is
/// non-deterministic across runs. This causes optimizer checkpoint mismatches
/// when save and load see different parameter orderings.
pub fn sorted_vars(varmap: &VarMap) -> Vec<Var> {
    sorted_named_vars(varmap)
        .into_iter()
        .map(|(_, var)| var)
        .collect()
}

/// Returns VarMap variables as (name, var) pairs sorted by name.
pub fn sorted_named_vars(varmap: &VarMap) -> Vec<(String, Var)> {
    let data = varmap
        .data()
        .lock()
        .expect("model variable mutex must not be poisoned in sorted_named_vars");
    let mut named: Vec<_> = data.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    named
}

/// Manages periodic saving of model parameters to disk during training.
///
/// Checkpoints are saved as `{prefix}{run_name}_iter_{iteration:08}{.suffix}.safetensors`.
/// Supports automatic cleanup of old checkpoints based on retention policy.
pub struct Checkpointer {
    /// Save checkpoint every N iterations
    save_every: usize,
    /// Directory where checkpoints will be saved
    checkpoint_dir: PathBuf,
    /// Name of the training run (used in checkpoint filenames)
    run_name: String,
    /// Whether to keep all checkpoints or only the latest ones
    keep_all: bool,
    /// Maximum number of checkpoints to keep (if keep_all is false)
    max_checkpoints: usize,
    /// Optional default filename prefix
    default_prefix: Option<String>,
    /// Optional default filename suffix (before extension)
    default_suffix: Option<String>,
}

impl Checkpointer {
    /// Returns the checkpoint path for the given iteration using default prefix/suffix.
    pub fn checkpoint_path(&self, iteration: usize) -> PathBuf {
        self.checkpoint_path_with(
            iteration,
            self.default_prefix.as_deref(),
            self.default_suffix.as_deref(),
        )
    }

    /// Creates a new checkpointer with default settings.
    ///
    /// Defaults: keeps 3 most recent checkpoints, no prefix/suffix.
    ///
    /// # Errors
    /// Returns an error if the checkpoint directory cannot be created.
    pub fn new(save_every: usize, checkpoint_dir: PathBuf, run_name: String) -> Result<Self> {
        Self::new_with_options(
            save_every,
            checkpoint_dir,
            run_name,
            false,
            DEFAULT_RETENTION,
            None,
            None,
        )
    }

    /// Creates a new checkpointer with custom retention and naming options.
    ///
    /// # Errors
    /// Returns an error if the checkpoint directory cannot be created.
    pub fn new_with_options(
        save_every: usize,
        checkpoint_dir: PathBuf,
        run_name: String,
        keep_all: bool,
        max_checkpoints: usize,
        default_prefix: Option<String>,
        default_suffix: Option<String>,
    ) -> Result<Self> {
        fs::create_dir_all(&checkpoint_dir)?;

        Ok(Self {
            save_every,
            checkpoint_dir,
            run_name,
            keep_all,
            max_checkpoints,
            default_prefix,
            default_suffix,
        })
    }

    /// Saves a checkpoint if the iteration is a multiple of `save_every`.
    ///
    /// Automatically cleans up old checkpoints based on retention policy.
    ///
    /// # Returns
    /// `true` if a checkpoint was saved, `false` otherwise.
    ///
    /// # Errors
    /// Returns an error if the checkpoint cannot be written or cleanup fails.
    #[allow(
        clippy::manual_is_multiple_of,
        reason = "Preserve the existing rejection of a zero checkpoint interval."
    )]
    pub fn checkpoint_item<T: Checkpointable + ?Sized>(
        &self,
        iteration: usize,
        item: &T,
        prefix: Option<&str>,
        suffix: Option<&str>,
    ) -> Result<bool> {
        if iteration > 0 && iteration % self.save_every == 0 {
            let _ = self.save_item(iteration, item, prefix, suffix)?;
            if !self.keep_all {
                self.cleanup_old_checkpoints()?;
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Unconditionally saves a checkpoint regardless of save interval.
    ///
    /// Useful for saving final or best models. Does not trigger cleanup.
    ///
    /// # Errors
    /// Returns an error if the checkpoint cannot be written.
    pub fn force_checkpoint_item<T: Checkpointable + ?Sized>(
        &self,
        iteration: usize,
        item: &T,
        prefix: Option<&str>,
        suffix: Option<&str>,
    ) -> Result<()> {
        let _ = self.save_item(iteration, item, prefix, suffix)?;
        Ok(())
    }

    /// Saves a checkpoint and returns the path where it was saved.
    ///
    /// # Errors
    /// Returns an error if the checkpoint file cannot be written.
    pub fn save_item<T: Checkpointable + ?Sized>(
        &self,
        iteration: usize,
        item: &T,
        prefix: Option<&str>,
        suffix: Option<&str>,
    ) -> Result<PathBuf> {
        let path = self.checkpoint_path_with(iteration, prefix, suffix);
        item.save_to_path(&path)?;
        info!("Saved checkpoint at iteration {} to {:?}", iteration, path);
        Ok(path)
    }

    /// Loads the most recent checkpoint matching the optional suffix filter.
    ///
    /// # Returns
    /// `Some((path, iteration))` if a checkpoint was found and loaded, `None` otherwise.
    ///
    /// # Errors
    /// Returns an error if the checkpoint file cannot be read or is corrupted.
    pub fn load_item_latest<T: Checkpointable + ?Sized>(
        &self,
        item: &mut T,
        suffix: Option<&str>,
    ) -> Result<Option<(PathBuf, usize)>> {
        if let Some((path, iter)) = self.latest_checkpoint_filtered(suffix)? {
            item.load_from_path(&path)?;
            info!("Loaded checkpoint from iteration {} at {:?}", iter, path);
            Ok(Some((path, iter)))
        } else {
            Ok(None)
        }
    }

    /// Returns the checkpoint path for the given iteration with explicit prefix/suffix.
    pub fn checkpoint_path_with(
        &self,
        iteration: usize,
        prefix: Option<&str>,
        suffix: Option<&str>,
    ) -> PathBuf {
        let mut name = String::new();
        if let Some(p) = prefix {
            name.push_str(p);
        }
        name.push_str(&self.run_name);
        name.push_str("_iter_");
        name.push_str(&format!("{:08}", iteration));
        if let Some(s) = suffix
            && !s.is_empty()
        {
            name.push('.');
            name.push_str(s);
        }
        name.push_str(CHECKPOINT_EXTENSION);
        self.checkpoint_dir.join(name)
    }

    /// Finds the highest positive iteration, excluding optimizer files.
    pub fn latest_checkpoint(&self) -> Result<Option<(PathBuf, usize)>> {
        self.latest_matching(|name| !name.contains(".optimizer."))
    }

    /// Finds the highest positive iteration with a matching dot-delimited suffix.
    /// Without a filter all files are eligible, including optimizer checkpoints.
    pub fn latest_checkpoint_filtered(
        &self,
        suffix: Option<&str>,
    ) -> Result<Option<(PathBuf, usize)>> {
        let pattern = suffix.map(|suffix| format!(".{suffix}."));
        self.latest_matching(|name| pattern.as_ref().is_none_or(|filter| name.contains(filter)))
    }

    fn latest_matching(&self, matches: impl Fn(&str) -> bool) -> Result<Option<(PathBuf, usize)>> {
        if !self.checkpoint_dir.exists() {
            return Ok(None);
        }

        let mut latest = None;
        let mut highest = 0;
        self.visit_checkpoints(|name, iteration, entry| {
            if iteration > highest && matches(name) {
                highest = iteration;
                latest = Some(entry.path());
            }
        })?;
        Ok(latest.map(|path| (path, highest)))
    }

    /// Visit only this run's checkpoints. Retention includes iteration zero.
    fn visit_checkpoints(&self, mut visit: impl FnMut(&str, usize, fs::DirEntry)) -> Result<()> {
        let prefix = format!("{}_iter_", self.run_name);
        for entry in fs::read_dir(&self.checkpoint_dir)? {
            let entry = entry?;
            let filename = entry.file_name();
            if let Some(name) = filename.to_str()
                && let Some(stem) = name.strip_prefix(&prefix)
                && let Some(stem) = stem.strip_suffix(CHECKPOINT_EXTENSION)
            {
                // Older checkpoints also use unpadded numbers. Read the leading digits.
                let digits = stem.bytes().take_while(u8::is_ascii_digit).count();
                if let Ok(iteration) = stem[..digits].parse() {
                    visit(name, iteration, entry);
                }
            }
        }
        Ok(())
    }

    /// Loads checkpoint data from a specific file into a VarMap.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read or has an invalid format.
    pub fn load_checkpoint(&self, checkpoint_path: &PathBuf, varmap: &mut VarMap) -> Result<()> {
        varmap.load(checkpoint_path)?;
        Ok(())
    }

    /// Loads the latest checkpoint into a VarMap.
    ///
    /// # Returns
    /// `Some(iteration)` if a checkpoint was found and loaded, `None` otherwise.
    ///
    /// # Errors
    /// Returns an error if the checkpoint exists but cannot be loaded.
    pub fn load_latest_checkpoint(&self, varmap: &mut VarMap) -> Result<Option<usize>> {
        if let Some((path, iteration)) = self.latest_checkpoint()? {
            self.load_checkpoint(&path, varmap)?;
            info!("Loaded checkpoint from iteration {}", iteration);
            Ok(Some(iteration))
        } else {
            info!("No checkpoint found for run '{}'", self.run_name);
            Ok(None)
        }
    }

    /// Removes old checkpoints, keeping only the most recent `max_checkpoints` iterations.
    ///
    /// Groups all files (model, optimizer, etc.) by iteration number and deletes
    /// entire groups beyond the retention limit. This prevents orphaned files when
    /// multiple checkpoint files exist per iteration.
    ///
    /// Called automatically by `checkpoint_item` when `keep_all` is false.
    fn cleanup_old_checkpoints(&self) -> Result<()> {
        let mut groups: BTreeMap<usize, Vec<PathBuf>> = BTreeMap::new();
        self.visit_checkpoints(|_, iteration, entry| {
            groups.entry(iteration).or_default().push(entry.path());
        })?;

        for path in groups
            .into_values()
            .rev()
            .skip(self.max_checkpoints)
            .flatten()
        {
            if let Err(error) = fs::remove_file(&path) {
                eprintln!("Warning: Failed to remove old checkpoint {path:?}: {error}");
            }
        }
        Ok(())
    }
}

/// Trait for types that can be saved to and loaded from checkpoint files.
///
/// Implement this trait to enable custom types to work with [`Checkpointer`].
pub trait Checkpointable {
    /// Saves the object's state to the specified path.
    fn save_to_path(&self, path: &Path) -> candle_core::Result<()>;

    /// Loads the object's state from the specified path.
    fn load_from_path(&mut self, path: &Path) -> candle_core::Result<()>;
}

impl Checkpointable for VarMap {
    fn save_to_path(&self, path: &Path) -> candle_core::Result<()> {
        self.save(path)
    }
    fn load_from_path(&mut self, path: &Path) -> candle_core::Result<()> {
        self.load(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::Init;
    use tempfile::tempdir;

    #[test]
    fn default_settings_create_the_run_directory_and_pad_iterations() -> Result<()> {
        let temp = tempdir()?;
        let dir = temp.path().join("checkpoints");
        let run = Checkpointer::new(10, dir.clone(), "test_run".into())?;

        assert_eq!(run.save_every, 10);
        assert_eq!(run.run_name, "test_run");
        assert!(dir.is_dir());
        assert_eq!(
            run.checkpoint_path(1000),
            dir.join("test_run_iter_00001000.safetensors")
        );
        assert_eq!(
            run.checkpoint_path_with(7, Some("best_"), Some("model")),
            dir.join("best_test_run_iter_00000007.model.safetensors")
        );
        Ok(())
    }

    #[test]
    fn latest_distinguishes_models_from_optimizer_and_filtered_files() -> Result<()> {
        let temp = tempdir()?;
        let dir = temp.path();
        let run = Checkpointer::new(1, dir.into(), "run".into())?;
        for name in [
            "run_iter_0.safetensors",
            "run_iter_.safetensors",
            "run_iter_oops1.safetensors",
            "run_iter_9999999999999999999999999.safetensors",
            "run_iter_20.safetensors.partial",
            "runner_iter_21.safetensors",
            "best_run_iter_22.safetensors",
        ] {
            fs::write(dir.join(name), [])?;
        }
        assert_eq!(run.latest_checkpoint()?, None);
        assert_eq!(run.latest_checkpoint_filtered(None)?, None);

        let model = dir.join("run_iter_10.model.best.safetensors");
        let optimizer = run.checkpoint_path_with(11, None, Some("optimizer"));
        for file in [&model, &optimizer, &dir.join("run_iter_9.safetensors")] {
            fs::write(file, [])?;
        }
        assert_eq!(run.latest_checkpoint()?, Some((model.clone(), 10)));
        assert_eq!(
            run.latest_checkpoint_filtered(Some("best"))?,
            Some((model, 10))
        );
        assert_eq!(run.latest_checkpoint_filtered(Some("opt"))?, None);
        assert_eq!(
            run.latest_checkpoint_filtered(Some("optimizer"))?,
            Some((optimizer.clone(), 11))
        );
        assert_eq!(run.latest_checkpoint_filtered(None)?, Some((optimizer, 11)));
        temp.close()?;
        assert_eq!(run.latest_checkpoint()?, None);
        assert_eq!(run.latest_checkpoint_filtered(None)?, None);
        Ok(())
    }

    #[test]
    fn restore_loads_model_weights_even_when_optimizer_is_newer() -> Result<()> {
        let temp = tempdir()?;
        let run = Checkpointer::new(1, temp.path().into(), "run".into())?;
        let mut restored = VarMap::new();
        let weight = |vars: &VarMap, value| {
            vars.get((), "weight", Init::Const(value), DType::F32, &Device::Cpu)
        };
        let restored_weight = weight(&restored, 0.0)?;
        assert_eq!(run.load_latest_checkpoint(&mut restored)?, None);
        for (iteration, value, suffix) in [(2, 17.0, None), (3, 23.0, Some("optimizer"))] {
            let vars = VarMap::new();
            let _ = weight(&vars, value)?;
            run.force_checkpoint_item(iteration, &vars, None, suffix)?;
        }
        assert_eq!(run.load_latest_checkpoint(&mut restored)?, Some(2));
        assert_eq!(restored_weight.to_scalar::<f32>()?, 17.0);
        let loaded = run.load_item_latest(&mut restored, Some("optimizer"))?;
        assert_eq!(
            loaded,
            Some((run.checkpoint_path_with(3, None, Some("optimizer")), 3))
        );
        assert_eq!(restored_weight.to_scalar::<f32>()?, 23.0);
        Ok(())
    }

    #[test]
    fn retention_operates_on_complete_iterations_of_one_run() -> Result<()> {
        let temp = tempdir()?;
        let dir = temp.path();
        let run =
            Checkpointer::new_with_options(2, dir.into(), "run".into(), false, 2, None, None)?;
        let other = [
            "runner_iter_1.safetensors",
            "run_iter_invalid.safetensors",
            "run_iter_1.safetensors.tmp",
        ];
        for name in other {
            fs::write(dir.join(name), b"untouched")?;
        }
        let vars = VarMap::new();
        for iteration in [0, 8, 10, 2] {
            for suffix in [None, Some("optimizer")] {
                run.force_checkpoint_item(iteration, &vars, None, suffix)?;
            }
        }
        assert!(!run.checkpoint_item(0, &vars, None, None)?);
        assert!(!run.checkpoint_item(11, &vars, None, None)?);
        assert!(!run.checkpoint_path(11).exists());
        assert!(run.checkpoint_path(0).exists());
        assert!(run.checkpoint_item(12, &vars, None, None)?);
        for iteration in [0, 2, 8, 10, 12] {
            assert_eq!(run.checkpoint_path(iteration).exists(), iteration >= 10);
            assert_eq!(
                run.checkpoint_path_with(iteration, None, Some("optimizer"))
                    .exists(),
                iteration == 10
            );
        }
        for name in other {
            assert_eq!(fs::read(dir.join(name))?, b"untouched");
        }
        Ok(())
    }

    #[test]
    fn keep_all_overrides_the_retention_limit() -> Result<()> {
        let temp = tempdir()?;
        let run = Checkpointer::new_with_options(
            1,
            temp.path().into(),
            "run".into(),
            true,
            1,
            None,
            None,
        )?;
        for iteration in 1..=3 {
            assert!(run.checkpoint_item(iteration, &VarMap::new(), None, None)?);
        }
        assert!(run.checkpoint_path(1).exists());
        assert_eq!(run.latest_checkpoint()?, Some((run.checkpoint_path(3), 3)));
        Ok(())
    }

    #[test]
    fn named_and_unnamed_optimizer_parameters_have_the_same_order() -> Result<()> {
        let vars = VarMap::new();
        for (name, value) in [("z", 3.0), ("a", 1.0), ("b", 2.0)] {
            let _ = vars.get((), name, Init::Const(value), DType::F32, &Device::Cpu)?;
        }
        let named = sorted_named_vars(&vars);
        assert_eq!(
            named
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["a", "b", "z"]
        );
        assert_eq!(
            sorted_vars(&vars)
                .iter()
                .map(|v| v.id())
                .collect::<Vec<_>>(),
            named.iter().map(|(_, v)| v.id()).collect::<Vec<_>>()
        );
        Ok(())
    }
}
