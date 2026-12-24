# Universal Dictation para LearnHarness

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · **Español**

Dictado en el dispositivo para LearnHarness. Ejecuta modelos MLX (GigaAM, Whisper MLX) en Apple Silicon y modelos GGUF (whisper.cpp) en cualquier otra plataforma, y deduce el formato a partir del contenido de la carpeta del modelo. Nada sale a la red: tu audio se queda en la máquina.

## Qué hace

Compatible con dos familias de modelos sin que tengas que indicar cuál tienes:

- **MLX** — GigaAM, Whisper MLX. Requiere Apple Silicon.
- **GGUF** — modelos de whisper.cpp en `.bin` o `.gguf`. Funciona en cualquier plataforma con los bindings adecuados.

Detecta el formato mirando los archivos, no una bandera de configuración. Si apuntas a una carpeta con `config.json` y `weights.safetensors` (o `model.safetensors`), carga MLX. Si apuntas a un archivo `.bin` o `.gguf`, carga whisper.cpp.

La detección de idioma está activada por defecto. También puedes fijar un idioma concreto si la detección automática falla. Hay más de 40 idiomas disponibles.

## Instalación

El `dist/` precompilado está en **GitHub Releases**: descarga `universal-dictation-dist.zip` del último release y descomprímelo como `universal-dictation/dist/`:

```bash
# Desde el recurso del release (sin Node/npm)
unzip universal-dictation-dist.zip -d "<carpeta-de-plugins>/universal-dictation/dist"
```

O compila desde el código fuente (requiere Node 20+ y Python 3.13+):

```bash
git clone https://github.com/FGJ666/universal-dictation-plugin.git
cd universal-dictation-plugin
npm install
npm run build
cp -r dist "<carpeta-de-plugins>/universal-dictation/dist"
```

O usa el script de instalación:

```bash
node universal-dictation-plugin/scripts/install-plugin-local.mjs "<carpeta-de-plugins>"
```

Reinicia LearnHarness (Cmd+Q y vuelve a abrirlo), entra en Settings → Community plugins y activa Universal Dictation.

## Modelos

### MLX (GigaAM, Whisper MLX)

Apunta la ruta del modelo a una carpeta que contenga `config.json`, `tokenizer.model` y `weights.safetensors` (o `model.safetensors`). Por ejemplo:

```
~/.lmstudio/models/aystream/GigaAM-v4-e2e-rnnt-mlx
```

Requiere `gigaam-mlx` desde GitHub (no está en PyPI) y `mlx-whisper`.

### GGUF (whisper.cpp)

Apunta a un archivo `.bin` o `.gguf`, o a una carpeta que lo contenga. Por ejemplo:

```
~/.lmstudio/models/OllmOne/whisper-medium-GGUF/
```

Requiere `pywhispercpp` o los bindings de Python de whisper.cpp. Si faltan los bindings, la carga GGUF muestra un error claro hasta que los añadas.

**Descarga integrada de modelos:** en Settings → Model, los modelos GGUF remotos (tiny, small, medium, large-v3) aparecen como "not installed". Al seleccionar uno se te pide confirmar la descarga desde el repositorio oficial `ggml-org/whisper.cpp`; el archivo se guarda en la carpeta de datos del plugin y queda disponible al instante.

## Ajustes

| Ajuste | Qué hace | Por defecto |
|---|---|---|
| Replace built-in dictation | Usa el botón Dictate de LearnHarness en lugar de Deepgram | On |
| Model | Lista con todos los modelos detectados (MLX locales + GGUF remotos). Elige "Custom…" para introducir una ruta manualmente. | — |
| Language | Auto, o un código concreto como `ru` o `en` | Auto |
| Future context | Cada cuánto aparecen palabras nuevas: 160, 320 o 640 ms | 320 ms |
| Precision | float16 usa menos memoria, float32 es algo más preciso | float16 |
| Preload | Carga el modelo al iniciar LearnHarness | On |
| Unload after | Libera el modelo tras esos minutos de inactividad. 0 lo mantiene cargado. | 30 |

320 ms y float16 son los valores por defecto porque ofrecen el mejor equilibrio entre velocidad y precisión en un portátil. Si te sobra memoria y quieres máxima precisión, cambia a 640 ms y float32.

## Integración con el dictado nativo

El dictado nativo de LearnHarness 0.9.3 incluye un selector de motor con **Custom transcription server**: envía audio multipart estilo OpenAI a `{customBaseUrl}/audio/transcriptions` y espera `{"text":"..."}` como respuesta. Este plugin sirve exactamente ese endpoint en loopback, por lo que el botón de micrófono nativo de LearnHarness transcribe con el modelo de este plugin (GigaAM, Whisper MLX, whisper.cpp GGUF). El bridge solo escucha en 127.0.0.1: el audio no sale del equipo. Este motor personalizado no necesita clave de API y el host le da un tiempo de espera de 300 s.

### Configuración

1. Actualiza LearnHarness a 0.9.3 o posterior.
2. Instala y activa este plugin (ver [Instalación](#instalación)).
3. En LearnHarness, abre Settings → Dictation y elige el motor **Custom transcription server**.
4. Fija la URL del servidor en `http://127.0.0.1:8770/v1`; debe coincidir con el puerto del bridge del plugin (8770 por defecto).
5. Deja el campo model vacío, o consulta [el campo model](#el-campo-model) más abajo.

El bridge viene activado por defecto (`bridgeEnabled: true`). Los ajustes del plugin son **Native dictation bridge (Custom transcription server)** y **Native dictation bridge port**.

El plugin incluye un entorno Python bloqueado (`uv.lock`) junto con sus recursos, por lo que el worker se inicia en segundos incluso en la primera ejecución, y las dependencias de gigaam-mlx/whisper quedan fijadas de forma reproducible.

### Cambiar el puerto o desactivar el bridge

- **Cambiar el puerto:** ajusta **Native dictation bridge port** en los ajustes del plugin y luego actualiza la URL del servidor en LearnHarness Settings → Dictation → Custom transcription server a `http://127.0.0.1:<puerto-nuevo>/v1`.
- **Desactivar el bridge:** desactiva **Native dictation bridge (Custom transcription server)** en los ajustes del plugin. El panel de dictado del propio plugin sigue funcionando.

### El campo model

El campo model de los ajustes de Custom transcription server elige qué modelo usa el bridge en cada petición:

- **Vacío, o coincide con el modelo seleccionado actualmente en el plugin** → el bridge usa el modelo configurado en el plugin.
- **El nombre de cualquier modelo que el plugin conoce** — los modelos detectados en `~/.lmstudio/models` más los ya descargados por el plugin — coincidente por nombre de modelo exacto, sin distinguir mayúsculas y nunca como substring → el bridge cambia en caliente el motor a ese modelo para la petición, sin tocar el ajuste del plugin. La primera petición tras el cambio tarda 3–6 s extra al cargar el modelo.
- **Un nombre que coincide con varios modelos conocidos** → el bridge responde HTTP 400 (ambiguo) en lugar de adivinar; indica la ruta completa del modelo.
- **Un nombre desconocido** → el bridge responde HTTP 400 con un mensaje claro.

Puedes consultar el estado del motor en cualquier momento con `GET http://127.0.0.1:8770/health`, que devuelve el motor y el modelo.

### Por lotes, no en streaming

El motor nativo funciona por lotes: el texto llega después de dejar de grabar; no hay parciales en vivo. El panel de dictado del propio plugin sigue ofreciendo transcripciones parciales en streaming: déjalo abierto si quieres ver el texto conforme hablas.

### ¿Por qué no LM Studio directamente?

LM Studio no tiene el endpoint `/audio/transcriptions` y no puede cargar arquitecturas no chat como `gigaam_mlx`, así que una URL de LM Studio no puede funcionar. Este bridge es la vía compatible para usar el mismo modelo con el botón de micrófono nativo.

### Solución de problemas

- **`EADDRINUSE`**: otro proceso ya usa el puerto. Cambia **Native dictation bridge port** en los ajustes del plugin (y la URL del servidor en LearnHarness).
- **«Custom transcription failed (NNN)»**: el código de estado indica qué pasó:
  - **400**: nombre de modelo desconocido o ambiguo (ver [el campo model](#el-campo-model)), o audio defectuoso.
  - **403**: cabecera Host ajena; el bridge solo sirve peticiones dirigidas a `127.0.0.1`/`localhost`.
  - **413**: audio que supera el límite de 10 minutos; graba un fragmento más corto.
  - **502**: el motor falló; revisa `GET /health` para ver el estado del motor.
  - **503**: hay una sesión de dictado activa en el panel: el bridge y el panel de streaming comparten un proceso de modelo. Termina o cancela la sesión y reintenta.
  - **504**: la transcripción superó el presupuesto de 280 s; el motor puede terminar igualmente, simplemente reintenta.

## Cómo usarlo

Activa el plugin, elige un modelo en Settings → Model y pulsa Dictate. El texto aparece en el campo activo mientras hablas. No hay interfaz adicional que aprender.

### Gestión de modelos

- **Instalar un modelo GGUF remoto:** en Settings → Model elige un modelo marcado como "not installed" (tiny, small, medium, large-v3). Confirma la descarga: el plugin lo trae de `ggml-org/whisper.cpp` y lo guarda en su carpeta de datos.
- **Eliminar un modelo descargado:** en la tarjeta Installation, cuando hay cargado un modelo gestionado por el plugin, aparece **Delete model** junto a "Restart engine". Púlsalo, confirma y el archivo se elimina.
- **Modelos propios:** elige "Custom…" en la lista Model para introducir cualquier ruta local o URL directa a un `.bin`, `.gguf` o carpeta de modelo MLX.
- **Validación dinámica:** el plugin comprueba la integridad del modelo al arrancar y al pulsar Dictate. Si la ruta configurada no contiene un modelo válido (falta `config.json` o los pesos en MLX, falta `.bin`/`.gguf` en GGUF), la tarjeta Installation muestra "Model not found at configured path" con la ruta real.

## Requisitos

- Python 3.13 o posterior
- `uv` (el plugin lo usa para ejecutar el worker de Python)
- Node 20 o posterior
- Para MLX: `gigaam-mlx`, `mlx-whisper`
- Para GGUF: `pywhispercpp` o los bindings de whisper.cpp
- `numpy`

## Licencia

GNU Affero General Public License v3.0 o posterior — consulta [LICENSE](LICENSE).
