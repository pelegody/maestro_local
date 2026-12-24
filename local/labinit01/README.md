# labinit01 deployment files

Copies of the launcher and configuration files that Maestro keeps outside git on this
machine. API keys and passcodes are blank. Maestro does not read this folder.

| Folder | Restore to |
| --- | --- |
| `Maestro-scheduler/` | `pinokio/api/Maestro-scheduler/`, with `app` linked to `../Maestro.git/app` |
| `Maestro-gpu1/` to `Maestro-gpu3/` | `pinokio/api/Maestro-gpuN/`, same `app` link (retired per-GPU launchers) |
| `Maestro.git/` | the Maestro checkout itself (`ENVIRONMENT`, `app/presets.json`, `app/wgp_config.json`) |

Models, LoRAs, Python environments, uploads, generated media, and saved prompts and job
history (`app/settings/`) are not in this repository.
