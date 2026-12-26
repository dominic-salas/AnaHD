# Releasing AnaHD

GitHub Actions is turned off for this repository, so pushing a tag builds nothing and pull
requests get no checks. The tests and the installer are run on a Windows PC, and the release
is made by hand. The full tests need an NVIDIA GPU; building the installer does not.

## Once per model: the model release

The model is not in git. The installer build (and source installs without a cached model)
download it from a release, checked against `MODEL_SHA256` in `src/anahd/model/weights.py`.

1. Make the shipped file from a training checkpoint (drops the optimizer state, FP16):

   ```
   uv run python tools/export_model.py <run>/v6_final.pt anahd-v6.pt
   ```

   It prints the SHA-256; it must equal `MODEL_SHA256` (update both `MODEL_NAME` and
   `MODEL_SHA256` for a new model, and the tag in `MODEL_URL`).
2. Publish it as its own release (tag `model-v6`, matching `MODEL_URL`):

   ```
   gh release create model-v6 anahd-v6.pt --title "AnaHD model v6" \
     --notes "Weights for the Learned cleaning (MIT). Used by the installer and source installs."
   ```

## Each version

1. Set the version in `pyproject.toml` and `src/anahd/__init__.py` (they must match the tag).
2. Write `docs/release-notes/v<version>.md` (the release text) and add the version to
   `CHANGELOG.md`.
3. Run the checks in [CONTRIBUTING.md](../CONTRIBUTING.md) on a GPU machine, with the whole
   test suite: `uv run pytest`.
4. Merge to `main`, then build the installer from that commit (below).
5. Install it, over the previous version if you can, and clean a short clip.
6. Tag the commit and push the tag: `git tag v<version> && git push origin v<version>`.
7. Make a draft release with the installer and its checksum, using a copy of the release
   notes with the line from `SHA256SUMS.txt` added at the end:

   ```
   gh release create v<version> dist/AnaHD-<version>-setup.exe dist/SHA256SUMS.txt --verify-tag --draft --title "AnaHD <version>" --notes-file notes.md
   ```
8. Read the draft on GitHub, then publish it.

## Building the installer

You need Windows, [uv](https://docs.astral.sh/uv/), [Inno Setup 6](https://jrsoftware.org/isinfo.php)
and an FFmpeg 9.0 GPL shared build for Windows, unpacked (the `win64-gpl-shared-9.0` zip from
[FFmpeg-Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases)). In PowerShell,
from a clean checkout:

```
uv sync --locked --extra app --group build
uv run --no-sync python scripts/third_party.py --check
uv run --no-sync python -c "from anahd.model.weights import resolve; print(resolve())"
uv run --no-sync python scripts/build_windows.py --ffmpeg <ffmpeg bin folder>
iscc /DAppVersion=<version> packaging\installer.iss
```

If the FFmpeg version (`ffmpeg -version`) is not the one `THIRD_PARTY_LICENSES.md` names, update
the FFmpeg notice in `scripts/third_party.py` and run that script first. The third line
downloads the model if it is not cached yet. `iscc` is in Inno Setup's install folder.

The installer lands in `dist\`; it must be under 2 GiB, GitHub's limit for a release file.
Then write its checksum:

```
$setup = "AnaHD-<version>-setup.exe"
$hash = (Get-FileHash "dist\$setup" -Algorithm SHA256).Hash.ToLower()
"$hash *$setup" | Set-Content dist\SHA256SUMS.txt -Encoding ascii
```

The repository must be public for anyone to download a release.

## If GitHub Actions is turned on again

`.github/workflows/release.yml` builds the installer on GitHub when a version tag is pushed
and makes the draft release itself. Skip the local build and step 7, and test the installer
from the draft before publishing. Running it by hand (Actions > Release > Run workflow) gives
the installer as a workflow artifact for 7 days, without a release.
