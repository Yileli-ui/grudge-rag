# grudge-rag

Backend server plugin for [Grudge Memory](https://github.com/Yileli-ui/Grudge-Memory), a long-term memory extension for SillyTavern.

> **This is a modified fork of [anima-rag](https://github.com/Ellinav/anima-rag) by Ellina.**
> It is not affiliated with or endorsed by the original author. See [Credits and license](#credits-and-license).

It provides the storage and retrieval side of the extension: a local vector store (vectra), BM25 indexes with jieba tokenization and a custom dictionary, rank fusion (RRF), optional rerank, message snapshots, a request-forwarding proxy for the secondary model, and an incident log. Log messages are in Chinese.

## Installation

```sh
cd SillyTavern/plugins
git clone https://github.com/Yileli-ui/grudge-rag
cd grudge-rag
npm install
```

`npm install` runs `patch-package`, which applies `patches/vectra+0.12.3.patch` (strict `$nin` matching in vectra's metadata filter).

Then set `enableServerPlugins: true` in SillyTavern's `config.yaml` and restart SillyTavern. The plugin registers its routes under `/api/plugins/grudge-rag/`.

The frontend extension is required: <https://github.com/Yileli-ui/Grudge-Memory>.

## Where data is stored

Everything is stored inside this plugin's folder and is ignored by git:

- `vectors/` - vector libraries, one folder per chat or knowledge base
- `data/bm25_indexes/` - BM25 indexes
- `data/sessions/`, `data/snapshots/` - session state and snapshots
- `data/incidents.jsonl` - incident log (errors and degraded runs), useful for troubleshooting

Back these folders up if you care about your memory data. If you are coming from anima-rag, copy `data/` and `vectors/` from `plugins/anima-rag/` into this folder; the frontend repository has a migration script for the rest of your SillyTavern data.

## Network note

Requests to the secondary model go through `/proxy/forward` and follow SillyTavern's `requestProxy` setting. Embedding and rerank requests are sent directly and do not use `requestProxy`. If your embedding or rerank provider is only reachable through a proxy, those two calls need the same proxy handling added.

## Tests

```sh
npm test
```

Some tests create and delete temporary indexes under `data/`. Run them on a copy if you have real data in this folder.

## Credits and license

grudge-rag is a derivative of **anima-rag** by **Ellina** ([Ellinav](https://github.com/Ellinav)):
<https://github.com/Ellinav/anima-rag>, synced up to version 0.2 (commit `4ee45d1`). It has been modified since; see [NOTICE](NOTICE).

The original work is licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).
This fork is released under the same license; the full text is in [LICENSE.txt](LICENSE.txt). (The original `package.json` listed MIT, but the repository's license file is CC BY-NC 4.0, so this fork follows the license file.)
**Non-commercial use only.** Provided as is, without warranty of any kind.

npm dependencies are installed separately and keep their own licenses.
