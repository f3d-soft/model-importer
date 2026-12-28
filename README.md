# Model Importer for SolidCraft

![cover](docs/cover.png)

Opens **Fusion 360 designs** (`.f3d`, `.f3z`) and **Alibre Design parts** (`.ad_prt`) from SolidCraft's
File > Open, and rebuilds each body as **native, editable SolidCraft features** wherever it can:
sketches, extrudes, revolves, holes with their counterbores, threads, fillets, chamfers and patterns,
instead of a plain imported solid.

## What it does

1. Reads the file with [cadmpeg](https://github.com/cadmpeg/cadmpeg) and opens it as an Import, as
   SolidCraft opens a STEP file. Bodies take the name Fusion shows for the design (or the file's
   name, for a design Fusion never saved under a name of its own).
2. For a one-body Fusion design, or a part split into halves, replays **Fusion's own timeline**: its sketches on their planes
   (and 3D sketches drawn on a plane),
   extrudes (one way or symmetric, drafted, or starting off the sketch plane), revolves, fillets,
   chamfers, shells, offset faces, mirrors, circular patterns, combines, moves, splits across a plane, sweeps along a sketched path, lofts between sketch outlines, threads and text, in Fusion's
   order and under Fusion's names. A design whose timeline
   holds a step the replay can't make yet goes on to step 3.
3. Otherwise works out each body's stock (a block at any angle, a turned profile, stacked plate sections) and
   its features, and writes them into the design as SolidCraft features. Plate outlines may have
   spline walls (drawn with Fusion's own control points), and free-form surfaces that are really
   flat, round, conical, spherical or toroidal are read as those shapes.
4. Checks every rebuilt body with a test build in SolidCraft before the design opens: volume, size,
   centre of mass and faces. A body that does not check stays imported, with the reason in the
   import report.
5. Reads the original a second way. Where the two volumes differ by more than 0.5 %, the import report
   says **Check this part**: one of them misread a face, so compare the part with the original. A
   design with over 4 MB of geometry, or a shape that can't be measured the second way, isn't
   compared.

Assemblies are rebuilt part by part: each part once where its component draws it, then placed where
the assembly puts it. An assembly of linked designs saved as `.f3d` doesn't hold their parts: export
it from Fusion as an `.f3z`, which does. Hidden bodies are left out, as Fusion shows the design. Alibre parts come in at
their true size whatever unit they were saved in.

Some surfaces can't be read yet (some of the procedural surfaces in Alibre parts). A body missing
faces comes in with holes and may be the wrong size, so it is never rebuilt, and the import report
marks it **Part incomplete**. In a design of several bodies, the others are still rebuilt.

It gives itself about two minutes; bodies not rebuilt by then stay imported, so a large design still
opens.

## STEP files

The plugin also reads STEP files, but SolidCraft's File > Open always reads a `.step` or `.stp` with
its own reader, so for STEP files it is reached only by naming it (a command script or an AI agent:
`file.import` with the format `model-importer.open`). To rebuild STEP files, use the desktop app
[Fusion to SolidCraft](https://github.com/f3d-soft/fusion-to-solidcraft), which converts many files at
a time.

## Permissions

- **Clock**: to keep to its time budget.
- It runs SolidCraft's test builds of its own result (`evaluate`), in a private session apart from
  your designs and files. It has no network access and reads only the file you open.

Needs SolidCraft 0.70.0 or newer (0.69.1 and earlier can leave the ball end off a handle), on Windows, macOS or Linux (it is a WebAssembly plugin).

## Building

    sh build.sh

makes `dist/model-importer-<version>.zip` (Rust with the `wasm32-unknown-unknown` target and
[wasm-tools](https://github.com/bytecodealliance/wasm-tools)). The recogniser in `src/shared` is the
one in Fusion to SolidCraft.

## Licence

Apache-2.0. See LICENSE and NOTICE.
