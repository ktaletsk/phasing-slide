# A molecule from random phases

**[Open the slide](https://ktaletsk.github.io/phasing-slide/)**

An interactive marimo-studio slide inspired by Figure 1 of Hopkins et al., "Experimental Phasing by Dynamical Electron Diffraction" ([bioRxiv 2026.12.21.775898](https://www.biorxiv.org/content/10.64898/2026.12.21.775898v1)).

**The diffraction data are simulated.** The authors say their measurements will go on Zenodo. Until then, `phasing.py` simulates tilted-beam diffraction from the public thiostrepton structure (PDB 9CQ0), then gives the Martynowycz lab's [Sspence](https://github.com/Martynowycz-Lab/SSpence) code (MIT) the intensities, amplitudes and geometry, but not the phases. The amplitudes are exact, so this is easier than the real experiment.

| Resolution | Reflections | Map correlation | Map correlation, shuffled |
|---|---|---|---|
| 5 Å | 61 | 0.997 | 0.112 |
| 4 Å | 114 | 0.988 | 0.064 |
| 3 Å | 250 | 0.988 | 0.158 |

The orange line uses one scale fitted per map, because the three-beam formula gets the pattern right but overshoots the size. The path diagram is schematic, not to scale.

## Build and view

The first build takes about a minute and needs a C++ compiler, because Sspence compiles its own code.

```bash
uvx marimo-studio view export slide --target phasing.py --output dist --force
```

```bash
python3 -m http.server 8941 --bind 127.0.0.1 --directory dist
```

Then open http://127.0.0.1:8941. The slide needs a web server and won't open as a file.

To explore the notebook:

```bash
uvx marimo edit --sandbox phasing.py
```

## License

The notebook and slide code are available under the [MIT License](LICENSE). Sspence is a separate MIT-licensed project by the Martynowycz lab. The structure comes from the Protein Data Bank entry [9CQ0](https://www.rcsb.org/structure/9CQ0).
