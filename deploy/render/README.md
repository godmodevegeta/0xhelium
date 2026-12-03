# Public demo on Render Free

The demo serves single scenarios, 3D replays, recorded Results, a recorded hardening example, and the Go1 Playground from one CPU web service.
The Playground downloads its model and controller assets on first use and runs its live simulation in the visitor's browser.
The demo profile disables live stress suites, discovery, and optimization so small instances remain available for visitors' scenarios and replays.

Create a Free Docker web service from the release branch with the root `Dockerfile` and health check `/api/health`.
Set the variables from `deploy/render/runtime.env` in the service environment.
Add `OPENROUTER_API_KEY` as a secret to enable plain-English scenarios.
The configured model uses OpenRouter's free tier, and the app's shared quota resets when its process restarts.
Manual editing works independently of the key and quota.

Render may suspend the instance when idle and discard visitor run history on a restart or redeploy.
The release includes the recorded hardening and Results data.
