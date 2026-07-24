//! Drop-in + bevy_egui: the host app uses bevy_egui normally; flo paints the
//! UI on top of the 3D scene.
//!
//! Run: cargo run --example drop_in_egui [FLO_BACKEND=vulkan|opengl]

use bevy::prelude::*;
use bevy::render::settings::WgpuSettings;
use bevy::render::RenderPlugin;
use bevy_egui::{egui, EguiContexts, EguiPlugin, EguiPrimaryContextPass};
use flo::FloRenderPlugin;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(RenderPlugin {
            render_creation: WgpuSettings {
                backends: None,
                ..default()
            }
            .into(),
            ..default()
        }))
        .add_plugins(FloRenderPlugin::default())
        .add_plugins(EguiPlugin::default())
        .add_systems(Startup, setup)
        .add_systems(EguiPrimaryContextPass, ui)
        .add_systems(Update, rotate)
        .run();
}

#[derive(Component)]
struct Spin;

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 2.5, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::default())),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.8, 0.3, 0.2),
            ..default()
        })),
        Transform::from_xyz(0.0, 0.5, 0.0),
        Spin,
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(10.0, 10.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.4, 0.5, 0.4),
            ..default()
        })),
    ));
}

fn ui(mut contexts: EguiContexts, time: Res<Time>) -> Result {
    egui::Window::new("flo + bevy_egui")
        .default_pos([16.0, 16.0])
        .show(contexts.ctx_mut()?, |ui| {
            ui.label(format!("elapsed: {:.1}s", time.elapsed_secs()));
            ui.horizontal(|ui| {
                let _ = ui.button("botão");
                ui.checkbox(&mut true.clone(), "checkbox");
            });
            ui.separator();
            ui.label("UI pintada pelo flo (egui-ash-renderer / egui_glow)");
        });
    Ok(())
}

fn rotate(mut q: Query<&mut Transform, With<Spin>>, time: Res<Time>) {
    for mut tf in &mut q {
        tf.rotate_y(time.delta_secs() * 0.8);
    }
}
