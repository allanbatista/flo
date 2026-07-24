# Exemplos renderizados pelo Bevy

## Responsabilidade

Mantém os nove exemplos diretos de Bevy compiláveis com a API 0.19.

## Entidades

- Cenas simples: `triangle_bevy.rs`, `cube_bevy.rs` e `wireframe_cube_bevy.rs`.
- Cenas glTF: `grapes_bevy.rs`, `grapes_1000_bevy.rs`, `aula_bevy.rs` e `mannequin_animation_bevy.rs`.
- Materiais e UI: `fluid_sim_bevy.rs` e `egui_bevy.rs`.

## Relações

- Os exemplos com janela manual usam `WinitPlugin::default()` e `bevy::image::ImagePlugin`; os que usam `PbrPlugin` também registram `CameraPlugin` para `ClearColor`, `MeshPlugin` para inicializar `Assets<Mesh>`, `GltfPlugin` para os manipuladores de extensões glTF, `LightPlugin` para recursos de luz e sombras e `GizmoPlugin` para os assets de visualização.
- Cenas glTF usam `WorldAssetRoot`; a animação aguarda `WorldInstanceReady`.
- A iluminação global usa `GlobalAmbientLight`; luzes usam `shadow_maps_enabled`.

## Fluxo

Cada exemplo monta uma `App`, registra plugins e sistemas, carrega assets quando necessário e executa o loop Bevy. Valide com `cargo check --release --example <nome>`.

## Fontes no codigo

- `examples/triangle_bevy.rs`
- `examples/cube_bevy.rs`
- `examples/wireframe_cube_bevy.rs`
- `examples/grapes_bevy.rs`
- `examples/grapes_1000_bevy.rs`
- `examples/fluid_sim_bevy.rs`
- `examples/aula_bevy.rs`
- `examples/mannequin_animation_bevy.rs`
- `examples/egui_bevy.rs`
