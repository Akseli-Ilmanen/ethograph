(target-open-from-link)=
# Open a session from a link

Another tool (a web page, a report, a script) can open a session in ethograph
with one click. Three pieces make that work: a **session file** that says what
the session is, the command **`ethograph open`**, and the link scheme
**`ethograph://`**.

---

## The session file

A small JSON file. Paths are absolute, or relative to the file itself.

```json
{
  "version": 1,
  "name": "2026-04-16_01",
  "pynapple": "pynapple",
  "alignment": ".ethograph/alignment.nwb",
  "video": "video",
  "units": "pynapple/units.npz",
  "import_labels": true
}
```

| Key | Required | What it is |
| --- | --- | --- |
| `version` | yes | The format version, `1`. |
| `pynapple` | one of the two | The data source: a pynapple file or folder, as on the start page. |
| `dataset` | one of the two | The data source: the session's `.nc` dataset. |
| `name` | no | Shown in the window title. |
| `id` | no | A short code for the session, unique among yours. Needed only for `ethograph unit`, below. |
| `alignment` | no | The alignment NWB (trial timing, media). Without it the one beside the data is used. |
| `metadata` | no | A table of per-trial metadata (one row per trial), shown in the trials table. |
| `video` | no | The folder holding the session's videos, or a list of video files that share one folder. |
| `import_labels` | no | `true` loads the labels with the session: the `labels.tsv` beside the session file if there is one, else the data source's own. `false` loads none. Left out, your own "Import labels" setting decides. |
| `units` | no | The units to show in the raster (a pynapple `TsGroup` file or a Kilosort folder). |

A key you leave out keeps whatever the GUI remembers for that data source from
the last time it was open (its video folder, units, metadata), so a session
file can be as short as `version` and the data source.

An unknown key or a value of the wrong type is an error and nothing opens. A
file that does not exist is reported by key and path, and the rest of the
session still opens, as long as the data source itself is there.

The session loads exactly as it would from the start page with the same paths
filled in.

---

## `ethograph open`

```
ethograph open <session.json> [--unit ID] [--trial ID] [--time S]
ethograph open "ethograph://open?session=<url-encoded path>&unit=ID"
```

- `--unit` filters the neuron table to that unit and selects it, so the raster
  (opened if it is not open yet) shows that unit alone. The filter sits on the
  table's `id` column; click that header to clear it and see the other units.
- `--trial` goes to that trial; `--time` puts the time cursor at that many
  seconds into it (into the current trial when no trial is given).

If an ethograph window is already open, the request goes to it and no second
window starts:

- the **same session** is already open: only the unit is selected and the
  trial and time are navigated to, nothing is reloaded;
- **another session** is open: that window closes, asking first about unsaved
  labels as it always does, and ethograph starts again on the new session.
  Cancel the prompt to keep the session that is open.

### One code for a session and a unit

When unit ids are written with their session in front, one code is enough:

```
ethograph register-sessions path/to/a/session.json path/to/b/session.json
ethograph unit 20250527010148
```

`register-sessions` stores each file under its own `id` (in `sessions.json` in
the global settings folder). `ethograph unit` finds the registered id the code
starts with, here `2025052701`, and reads the rest as the unit number, here
`0148`, so unit 148. `--trial` and `--time` work as for `ethograph open`.

---

## `ethograph://` links

```
ethograph://open?session=<url-encoded path>&unit=<id>&trial=<id>&time=<seconds>
```

Only `open` is understood, and only these four parameters; `session` is
required and must be an existing local session file (`.json`). Anything else
is refused with a message. A link only ever loads a session: it cannot write,
delete or run anything.

An example in HTML:

```html
<a href="ethograph://open?session=D%3A%5Cdata%5C2026-04-16_01%5Cethograph_session.json&unit=82">
  open unit 82 in ethograph
</a>
```

### Registering the scheme

The operating system has to be told once that `ethograph://` belongs to
ethograph:

```
ethograph register-links
ethograph unregister-links
```

Both are per user and need no administrator rights; `register-links` prints
what it registered.

| Platform | What is registered |
| --- | --- |
| Windows | `HKEY_CURRENT_USER\Software\Classes\ethograph`, running this environment's Python with `-m ethograph open "%1"`. |
| Linux | `~/.local/share/applications/ethograph-link.desktop` as the handler of `x-scheme-handler/ethograph` (through `xdg-mime`). |
| macOS | Not supported yet: the system only accepts a URL scheme from an app bundle. `ethograph open` works. |

The registration points at the Python environment it was run from; run it
again after moving or recreating the environment.

The first time a page opens an `ethograph://` link, the browser asks whether
it may open ethograph. It asks once per site.

### Checking that it works

1. `ethograph register-links`
2. `ethograph open path/to/session.json`: the session opens.
3. With that window open, paste an `ethograph://open?session=…&unit=…` link
   for the same session into the browser's address bar: the window comes to
   the front with that unit selected, and no second window starts.
