# Ecossistema Bevy

## Responsabilidade

Define a resolução direta das APIs Bevy e egui usadas pela biblioteca e pelos exemplos.

## Entidades

- `bevy` `0.19` com recursos de janela, imagens, serialização e fontes.
- `bevy_egui` `0.41`.
- `egui` `0.35`.
- `egui_legacy` (alias de `egui` `0.32`) para `egui-ash-renderer` `0.9`.

## Relações

- O projeto declara as três dependências em `Cargo.toml`.
- `bevy_egui` `0.41` resolve `egui` `0.35` e crates Bevy `0.19`.
- O renderer Vulkan usa somente `egui_legacy`, pois `egui-ash-renderer` `0.9` requer `egui` `0.32`.
- `Cargo.lock` fixa a resolução reproduzível dessas versões.

## Fluxo

O Cargo lê `Cargo.toml`, resolve as versões no registry e grava a resolução em `Cargo.lock`; a biblioteca e os exemplos consomem essa resolução na compilação.

## Fontes no codigo

- `Cargo.toml`
- `Cargo.lock`
