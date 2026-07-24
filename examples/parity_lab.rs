//! Deterministic parity scenes for flo vs Bevy comparison.
//!
//! SCENE=<name> selects the scene; BACKEND=bevy renders with wgpu, otherwise
//! flo (FLO_BACKEND=vulkan|opengl). The camera is static so screenshots are
//! reproducible. scripts/parity_check.sh drives this.
//!
//!   SCENE=basic BACKEND=bevy   cargo run --release --example parity_lab
//!   SCENE=basic FLO_BACKEND=vulkan cargo run --release --example parity_lab

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::settings::WgpuSettings;
use bevy::render::RenderPlugin;
use flo::FloRenderPlugin;

fn scene_name() -> String {
    std::env::var("SCENE").unwrap_or_else(|_| "basic".into())
}

fn main() {
    let bevy_native = std::env::var("BACKEND").is_ok_and(|b| b == "bevy");
    let mut app = App::new();
    if bevy_native {
        app.add_plugins(DefaultPlugins);
    } else {
        app.add_plugins(DefaultPlugins.set(RenderPlugin {
            render_creation: WgpuSettings {
                backends: None,
                ..default()
            }
            .into(),
            ..default()
        }))
        .add_plugins(FloRenderPlugin::default());
    }
    app.add_systems(Startup, setup).run();
}

/// Shared camera + key light, so every scene frames the same way.
fn spawn_common(commands: &mut Commands, fog: bool) {
    let mut cam = commands.spawn((
        Camera3d::default(),
        // Flo tonemaps ACES fitted today; align the Bevy reference until Phase 3.
        Tonemapping::AcesFitted,
        Transform::from_xyz(0.0, 3.0, 7.0).looking_at(Vec3::new(0.0, 0.5, 0.0), Vec3::Y),
    ));
    if fog {
        cam.insert(DistanceFog {
            color: Color::srgb(0.6, 0.65, 0.7),
            falloff: FogFalloff::Exponential { density: 0.12 },
            ..default()
        });
    }
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn ground(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(14.0, 14.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.4, 0.5, 0.4),
            ..default()
        })),
    ));
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let scene = scene_name();
    let fog = scene == "fog";
    spawn_common(&mut commands, fog);
    ground(&mut commands, &mut meshes, &mut materials);

    match scene.as_str() {
        "alpha" => {
            let sphere = meshes.add(Sphere::new(0.5));
            for (i, (mode, color)) in [
                (AlphaMode::Blend, Color::srgba(0.2, 0.4, 1.0, 0.5)),
                (AlphaMode::Premultiplied, Color::srgba(0.2, 1.0, 0.4, 0.5)),
                (AlphaMode::Add, Color::srgba(1.0, 0.8, 0.2, 0.6)),
                (AlphaMode::Multiply, Color::srgba(0.9, 0.3, 0.3, 0.7)),
            ]
            .into_iter()
            .enumerate()
            {
                commands.spawn((
                    Mesh3d(sphere.clone()),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: color,
                        alpha_mode: mode,
                        ..default()
                    })),
                    Transform::from_xyz(-2.7 + i as f32 * 1.8, 0.6, 1.5),
                ));
            }
        }
        // "basic" and "fog" share the same geometry (fog adds the component).
        _ => {
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::default())),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.8, 0.3, 0.2),
                    ..default()
                })),
                Transform::from_xyz(0.0, 0.5, 0.0),
            ));
            commands.spawn((
                Mesh3d(meshes.add(Sphere::new(0.6))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.3, 0.4, 0.85),
                    perceptual_roughness: 0.3,
                    metallic: 0.7,
                    ..default()
                })),
                Transform::from_xyz(-2.0, 0.6, 1.0),
            ));
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::new(0.8, 1.6, 0.8))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.85, 0.75, 0.2),
                    ..default()
                })),
                Transform::from_xyz(2.2, 0.8, -0.5),
            ));
        }
    }
}
