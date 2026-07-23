# Bootstrap da aplicação Bevy

## Responsabilidade

Cria a `App` Bevy com os plugins necessários para janela, renderização, cena, glTF e animação.

## Entidades

- `setup_bevy_app`: inicializa a aplicação com dimensões padrão.
- `setup_bevy_app_with_window`: inicializa a aplicação com janela configurável.
- `WinitPlugin`: integra a janela ao loop de eventos sem parâmetro genérico no Bevy 0.19.
- `KeyboardFocusLost`: é registrado como mensagem pelo Bevy 0.19.
- `MeshPlugin`: inicializa `Assets<Mesh>`, exigido por `PbrPlugin` no Bevy 0.19.
- `GltfPlugin`: inicializa os manipuladores de extensões glTF antes de `PbrPlugin`.
- `LightPlugin`: inicializa os recursos de luz e sombras usados pelo extrator PBR.
- `GizmoPlugin`: inicializa os assets usados pela visualização de luzes.
- `CameraPlugin`: inicializa `ClearColor` para os alvos de visualização.

## Relações

- `setup_bevy_app` delega para `setup_bevy_app_with_window`.
- `setup_bevy_app_with_window` registra `WinitPlugin`, `KeyboardFocusLost`, `CameraPlugin`, `MeshPlugin`, `LightPlugin`, `GltfPlugin` e `GizmoPlugin` para o pipeline PBR.

## Fluxo

O consumidor chama uma das funções públicas, que monta a `App`, configura a janela e registra os plugins Bevy antes de devolvê-la.

## Fontes no codigo

- `src/lib.rs`
