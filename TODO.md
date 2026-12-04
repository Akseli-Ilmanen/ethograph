

0) IMPORTANT: go through references.md and make sure all are correct.


1) Create small gifs (low resolution).For github readme and maybe other place holders, as short demo.
2) Discussion with Heberto. You can load in VAME/others? predictions as nwb, pynapple extracts intervalset, and load those as predictions. You don't get confidence,
and they have to save as nwb.
4) Boris IO, the following may be helpful
https://neuroconv.readthedocs.io/en/main/conversion_examples_gallery/behavior/boris.html
https://neuroconv.readthedocs.io/en/main/conversion_examples_gallery/behavior/moseq_keypoints.html
7) update video in branches.md in docs
8) variable schema, formalize for comparisons, and adjust docs and mentions of it in some files in examples/
10) ### Miscellaneous
If your `NWB` files contains pose or spike times, you can visualize them for free in the GUI.
- **Pose.** neuroconv's `DeepLabCutInterface` (and the SLEAP and LightningPose
  ones) write ndx-pose into the same file. Give it the video as `source_video`
  and Ethograph pairs the pose to that camera. Or leave the pose file beside the
  `.nwb` and pair it with {func}`~ethograph.pair_media`, as in step 6; both
  end up on the same overlay.
- **Spike sorting.** `KiloSortSortingInterface` writes the units, which gives
  you the raster. The {ref}`Phy-like viewer <target-ephys-viewers>` reads
  waveforms straight off the raw binary and still needs the Kilosort folder
  selected in the GUI.
-> VERIFY THIS WORKS
11) in docs/segment we mention that we take dataset structure where mapping.txt is single class per frame, put for multi label, mult individual this breaks down. Inestigate how claude solved this.
12) project.yaml: move the remote label backup (path, mode, depth) from gui_settings.yaml to the project, since a backup target is per study; paths in project.yaml must be checked on load like every other path. Also still open from ADR 0013: rename `.ethograph/alignment.nwb` to `session.nwb` (52 files, read the old name as a fallback).
13) Simplify once pynaviz starts its decode worker with `spawn` on macOS (PR drafted from `video_plot.py`'s `set_start_method("fork", force=True)` block; check the installed pynaviz's `WORKER_START_METHOD` or that block): delete `_spawn_decode_workers_on_macos()` and its call plus the `multiprocessing`/`sys` imports in `ethograph/gui/pygfx_video.py`. Keep the cold-worker fallback and the render-chain nudge in `VideoSync.seek_to_frame` (`gui/video_sync.py`): a spawned worker still takes ~2 s to serve its first frame, and the stalled-animate nudge is ours, not pynaviz's.

14) add documentation for ephys functionality -> move parts out of ephys.md, separate IO and tools section

15) Mesh visualisation (`ethograph/skeleton/mesh.py`, `gui/plots_skeleton.py`, `projects/crowlab/meshes/`) is a stopgap, likely to be replaced: it re-fits the mesh to the keypoints every frame (Umeyama + median scale), which is only an approximation. Replace with a stored rigid fit of the template (per-animal scale + per-frame pose saved once, not re-approximated at draw time). Parts of the current commit (PLY reader, landmarks files, meshes folder) will likely be kept or redone.

16) Classroom: open a Google Colab notebook from the GUI. Tested with students: the major hassle was installing Python, getting an IDE and installing notebooks, which differed a lot across machines. From the GUI, the user opens a Colab notebook with the data they currently have open, and makes plots there.
- Classroom setup has the user define a folder that is not `~/.ethograph`; it gets something like a `code/` folder where the scripts and the Colab notebook are saved.
- The notebook/scripts include typical analyses with movement and pynapple: visualise an example speed trajectory or position (see the movement docs examples), pynapple perievent around the labels the user placed.

17) Classroom: batch tag detection. Right now animal tracking with the tags works per video separately, with separate saved `.nc` files. Users who loaded multiple videos from multiple trials in the GUI should get a batch tag detection mode, one file to store the result, and some example scripts for what they can do with it.
