//! Env-gated visual validation: set `FLO_SCREENSHOT=/path/out.png` to capture after 2s and exit.

use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use std::path::PathBuf;

pub fn auto_screenshot(mut commands: Commands, time: Res<Time>, mut state: Local<u8>) {
    let Ok(path) = std::env::var("FLO_SCREENSHOT") else {
        return;
    };
    if *state == 0 && time.elapsed_secs() >= 2.0 {
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(PathBuf::from(path)));
        *state = 1;
    } else if *state == 1 && time.elapsed_secs() >= 3.5 {
        std::process::exit(0);
    }
}
