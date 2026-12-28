# Pyroclast in Docker (Linux)

Runs the server without installing ROCm or Rust on the host. The host needs the `amdgpu` driver and Docker with Compose.

The image is built on AMD's `rocm/dev-ubuntu-24.04:10.2.0-full`: a download of about 9 GB, about 23 GB on disk.

## Start

1. Put the model in a folder, for example `~/models`. See [MODELS.md](MODELS.md).
2. Write a file `.env` beside `compose.yaml`:

   ```sh
   VIDEO_GID=44            # getent group video
   RENDER_GID=993          # getent group render
   MODELS=/home/you/models
   MODEL=NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
   DRAFT=/models/mtp       # folder with the draft model, or leave out
   CTX=131072
   RAM=42                  # GiB of RAM for the model
   MEM_LIMIT=54g           # hard limit of the container
   CHIPS=gfx1100           # optional: build the GPU code for your card only
   ```

3. Build and start:

   ```sh
   docker compose up -d --build
   curl http://127.0.0.1:8083/health
   ```

The server answers at `http://127.0.0.1:8083/v1`.

## Good to know

- **Memory:** set `RAM` and `MEM_LIMIT` to what your PC can spare. If the container reaches its limit it is stopped, and the rest of the PC stays usable. Keep `MEM_LIMIT` well above `RAM`, because parked chats and other buffers come on top of it, as in the example above.
- **Build time:** without `CHIPS` the GPU code is built for all 13 supported chips, which takes longer.
- **Network:** the container uses the host's network, which needs Linux. A `ports:` entry has no effect; change `PORT` instead.
- **User:** the container runs as user 1000. Set `PUID` and `PGID` if yours differ, so that it can write the profile file beside the model.
- **Other commands:** stop the server first (`docker compose down`), then for example:

  ```sh
  docker compose run --rm pyroclast probe
  M="--model /models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --draft /models/mtp --eyes off --ram 42"
  docker compose run --rm pyroclast check --at 3000 --n 12 $M
  docker compose run --rm pyroclast bench --pp 8000 --tg 256 $M
  ```
- **Tested** on an RX 7900 XTX with Arch Linux as the host, with NemoChonk.
- **Not covered:** the page in the browser (`pyroclast ui`), its saved chats and settings, and pictures (they need Python's Pillow in the image).
