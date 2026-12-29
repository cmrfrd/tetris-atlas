//! Build, replay and index the directed graph for the Atlas website.
mod index;
mod layer;
mod policy;
mod walk;

use anyhow::{Result, bail};
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [action] if action == "replay" => policy::replay(),
        [action, dir] if action == "check" => {
            let result = walk::check(Path::new(dir))?;
            eprintln!("fully replayed {result:?}");
            Ok(())
        }
        [action, dir] if action == "index" => index::build(Path::new(dir), None),
        [action, dir, limit] if action == "walk" => walk::walk(Path::new(dir), limit.parse()?),
        [action, dir, limit] if action == "preview" => {
            index::build(Path::new(dir), Some(limit.parse()?))
        }
        _ => bail!("expected replay | walk DIR LIMIT | check DIR | index DIR | preview DIR LAYERS"),
    }
}
