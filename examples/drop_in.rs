//! Drop-in usage: an existing Bevy app keeps its DefaultPlugins configuration
//! and swaps only the drawing layer for Flo.
//!
//! Run: cargo run --example drop_in [FLO_BACKEND=vulkan|opengl]
//! Reference render with Bevy's own wgpu path: BACKEND=bevy

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::settings::WgpuSettings;
use bevy::render::RenderPlugin;
use flo::FloRenderPlugin;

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
    app.add_systems(Startup, setup)
        .add_systems(Update, rotate);
    // RESIZE_TEST=1: change the window size at runtime (exercises swapchain
    // recreation / GL surface resize).
    if std::env::var("RESIZE_TEST").is_ok_and(|v| v == "1") {
        app.add_systems(Update, resize_test);
    }
    app.run();
}

fn resize_test(mut windows: Query<&mut Window>, time: Res<Time>) {
    let Ok(mut window) = windows.single_mut() else {
        return;
    };
    let t = time.elapsed_secs();
    let target = if t > 6.0 {
        (1600.0, 900.0)
    } else if t > 3.0 {
        (800.0, 500.0)
    } else {
        (1280.0, 720.0)
    };
    if window.resolution.width() != target.0 {
        window.resolution.set(target.0, target.1);
    }
}

#[derive(Component)]
struct Spin;

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut cam = commands.spawn((
        Camera3d::default(),
        // Flo tonemaps with ACES fitted; align the Bevy reference path.
        Tonemapping::AcesFitted,
        Transform::from_xyz(0.0, 2.5, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    // FOG_TEST=1: exponential distance fog.
    if std::env::var("FOG_TEST").is_ok_and(|v| v == "1") {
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
    commands.spawn((
        SpotLight {
            intensity: 8_000_000.0,
            color: Color::srgb(1.0, 0.9, 0.7),
            range: 20.0,
            outer_angle: 0.5,
            inner_angle: 0.3,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-3.0, 4.0, 2.0).looking_at(Vec3::new(-1.0, 0.0, 0.0), Vec3::Y),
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
    // One sphere per transparent alpha mode.
    let sphere = meshes.add(Sphere::new(0.4));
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
            Transform::from_xyz(-2.25 + i as f32 * 1.5, 0.5, 2.0),
        ));
    }
}

fn rotate(mut q: Query<&mut Transform, With<Spin>>, time: Res<Time>) {
    for mut tf in &mut q {
        tf.rotate_y(time.delta_secs() * 0.8);
    }
}
