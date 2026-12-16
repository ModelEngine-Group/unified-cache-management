# User guide

Connect and operate UCM. For a first deployment, select installation artifacts and follow one engine quickstart to establish a working cache path. Then choose other backends or expand the deployment.

| Task | Start here | Expected outcome |
| --- | --- | --- |
| Check the environment and install | [Support](support-matrix/index.md), [installation](quick_start/index.md) | Compatible engine, device and backend dependencies |
| Run a first service | [Quickstarts](quick_start/index.md) | A UCM-enabled engine and verified external reuse |
| Change storage | [Developer guide: Cache Configuration](../developer-guide/cache-configuration/index.md) | A backend configured for persistence or sharing |
| Deploy on a cluster or separate P/D | [Deployment](frameworks/index.md) | A service with explicit request entry points and KV paths |
| Launch a particular model | [Model Tour](model-tour/index.md) | Model settings combined with UCM configuration |
| Switch UCM on or off without a restart | [Runtime mode control](observability/runtime-mode.md) | A confirmed effective mode through the engine's HTTP API |
| Check behavior or diagnose a failure | [Operations](observability/index.md) | Interpretable cache, transfer and health observations |

Detailed settings belong in the [configuration reference](../reference/config-parameters.md). For internal calls and code changes, continue with the [developer guide](../developer-guide/index.md).
