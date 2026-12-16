#!/usr/bin/env python
# coding: utf-8

"""
Standalone nulling-interferometer demo pipeline.

The file intentionally does not import LIFEsim.  It keeps the same high-level
physics used by the previous demo, but exposes the four integration modules
through a small backend/data-hub contract:

    OSM   -> target spectral/spatial model
    HCSCM -> sampling configuration generator
    HCDM  -> detector sampling model
    HCCM  -> data processing and reconstruction

Modules read named inputs from DataHub and return named outputs to the backend.
The backend is the only component that publishes a module's outputs for later
modules, which avoids hidden module-to-module coupling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["image.origin"] = "lower"


# ---------------------------------------------------------------------------
# LIFEsim-compatible constants and helper functions
# ---------------------------------------------------------------------------

H_PLANCK = 6.62607e-34
K_BOLTZMANN = 1.380649e-23
C_LIGHT = 2.99792e8
M_PER_PC = 3.086e16
RADIUS_SUN = 6.947e8
RADIUS_EARTH = 6.371e6


def ensure_output_dirs(base_dir: str | Path) -> Path:
    base = Path(base_dir)
    (base / "data").mkdir(parents=True, exist_ok=True)
    (base / "output_image").mkdir(parents=True, exist_ok=True)
    return base


def get_wl_bins_const_spec_res(wl_min: float, wl_max: float, spec_res: float):
    """Create wavelength bins with constant spectral resolution."""
    wl_edge = wl_min
    wl_bins, wl_bin_widths, wl_bin_edges = [], [], [wl_edge]

    while wl_edge < wl_max:
        wl_bin_width = wl_edge / spec_res / (1.0 - 1.0 / spec_res / 2.0)
        if wl_edge + wl_bin_width > wl_max:
            wl_bin_width = wl_max - wl_edge

        wl_center = wl_edge + wl_bin_width / 2.0
        wl_edge += wl_bin_width
        wl_bins.append(wl_center)
        wl_bin_widths.append(wl_bin_width)
        wl_bin_edges.append(wl_edge)

    return (
        np.array(wl_bins) * 1e-6,
        np.array(wl_bin_widths) * 1e-6,
        np.array(wl_bin_edges) * 1e-6,
    )


def planck_photon_law_wavelength(wavelength_m: np.ndarray, temp_k: np.ndarray | float):
    """Photon spectral radiance in ph s^-1 m^-3 sr^-1."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        fgamma = (
            2.0
            * C_LIGHT
            / (wavelength_m**4)
            / (np.exp(H_PLANCK * C_LIGHT / wavelength_m / K_BOLTZMANN / temp_k) - 1.0)
        )
    return np.nan_to_num(fgamma, nan=0.0, posinf=0.0, neginf=0.0)


def black_body(
    mode: str,
    bins: np.ndarray,
    width: np.ndarray,
    temp: np.ndarray | float,
    radius: float | None = None,
    distance: float | None = None,
):
    """LIFEsim-compatible black-body photon flux integrated over each bin."""
    flux = planck_photon_law_wavelength(bins, temp) * width

    if mode == "wavelength":
        return flux
    if radius is None or distance is None:
        raise ValueError("star/planet mode requires radius and distance")
    if mode == "star":
        return flux * np.pi * ((radius * RADIUS_SUN) / (distance * M_PER_PC)) ** 2
    if mode == "planet":
        return flux * np.pi * ((radius * RADIUS_EARTH) / (distance * M_PER_PC)) ** 2
    raise ValueError(f"Unsupported black_body mode: {mode}")


def plot_map_in_first_and_last_wave(
    bus,
    data_plot,
    vmax=1,
    vmin=-1,
    title="",
    rmas_list=None,
    log_plot=False,
    label_cb="",
    save_fn=None,
):
    from matplotlib.colors import LogNorm

    rmas_list = bus.data.inst["hfov_mas"] if rmas_list is None else rmas_list
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)

    norm = LogNorm(vmin=max(vmin, 1e-300), vmax=vmax) if log_plot else None
    im1 = ax1.imshow(
        data_plot[0],
        cmap="viridis",
        norm=norm,
        vmin=None if log_plot else vmin,
        vmax=None if log_plot else vmax,
        extent=[-rmas_list[0], rmas_list[0], -rmas_list[0], rmas_list[0]],
    )
    im2 = ax2.imshow(
        data_plot[-1],
        cmap="viridis",
        norm=norm,
        vmin=None if log_plot else vmin,
        vmax=None if log_plot else vmax,
        extent=[-rmas_list[-1], rmas_list[-1], -rmas_list[-1], rmas_list[-1]],
    )

    ax1.set_xlabel(r"$\Delta$RA (mas)")
    ax1.set_ylabel(r"$\Delta$Dec (mas)")
    ax1.set_title(r"$\lambda$={:.1f}$\mu$m".format(bus.data.inst["wl_bins"][0] * 1e6))
    ax2.set_xlabel(r"$\Delta$RA (mas)")
    ax2.set_ylabel(r"$\Delta$Dec (mas)")
    ax2.set_title(r"$\lambda$={:.1f}$\mu$m".format(bus.data.inst["wl_bins"][-1] * 1e6))
    fig.colorbar(im1 if im1 is not None else im2, ax=[ax1, ax2], label=label_cb)
    plt.suptitle(title, fontsize=16)
    if save_fn is not None:
        plt.savefig(save_fn)
    plt.close(fig)


def plot_map_transmission(
    data_plot,
    vmax=1,
    vmin=-1,
    title="",
    rmas=100,
    label_cb="",
    axtitle=None,
    save_fn=None,
):
    axtitle = axtitle or [""] * len(data_plot)
    fig, ax = plt.subplots(1, len(data_plot), figsize=(5 * len(data_plot), 5), constrained_layout=True)
    ax = np.atleast_1d(ax)
    cax = None
    for i, image in enumerate(data_plot):
        cax = ax[i].imshow(
            image,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            extent=[-rmas, rmas, -rmas, rmas],
        )
        ax[i].set_xlabel(r"$\Delta$RA (mas)")
        ax[i].set_ylabel(r"$\Delta$Dec (mas)")
        ax[i].set_title(axtitle[i])
    fig.colorbar(cax, ax=ax, label=label_cb, pad=0.01)
    plt.suptitle(title, fontsize=16)
    if save_fn is not None:
        plt.savefig(save_fn)
    plt.close(fig)


def rotate_points(points: np.ndarray, angle_degrees: float):
    angle_radians = np.radians(angle_degrees)
    rot = np.array(
        [
            [np.cos(angle_radians), -np.sin(angle_radians)],
            [np.sin(angle_radians), np.cos(angle_radians)],
        ]
    )
    return np.dot(points, rot)


def cal_bg_poi_t(bus, bg, phi_n=360, int_1t=1000.0, mark_poisson=False):
    if bg.shape[-1] != phi_n:
        bg_reshape = np.reshape(bg, (bg.shape[-1], 1, 1))
        bg_reshape = np.tile(bg_reshape, (1, 1, phi_n))
    else:
        bg_reshape = bg

    expected = bg_reshape * int_1t * bus.data.inst["eff_tot"]
    return np.random.poisson(expected) if mark_poisson else expected


def cal_2(bus, bg3, bg4, phi_n=360, int_1t=1000.0, mark_poisson=False):
    return (
        cal_bg_poi_t(bus, bg3, phi_n=phi_n, int_1t=int_1t, mark_poisson=mark_poisson),
        cal_bg_poi_t(bus, bg4, phi_n=phi_n, int_1t=int_1t, mark_poisson=mark_poisson),
    )


def get_perturbed_transmission(alpha, beta, wl, L, q, pistons):
    """Transmission modes 3 and 4 with piston OPD on the four collectors."""
    x_pos = np.array([L, L, -L, -L])
    y_pos = np.array([q * L, -q * L, -q * L, q * L])

    fields = []
    for k in range(4):
        phase = 2.0 * np.pi * (x_pos[k] * alpha + y_pos[k] * beta) / wl
        phase += 2.0 * np.pi * pistons[k] / wl
        fields.append(np.exp(1j * phase))

    v0, v1, v2, v3 = fields
    w3 = 0.5 * (v0 - v3 + 1j * v1 - 1j * v2)
    w4 = 0.5 * (v0 - v3 - 1j * v1 + 1j * v2)
    return np.abs(w3) ** 2 / 4.0, np.abs(w4) ** 2 / 4.0


# ---------------------------------------------------------------------------
# Standalone instrument state and transmission map
# ---------------------------------------------------------------------------


@dataclass
class MockOptions:
    array: dict[str, Any] = field(
        default_factory=lambda: {
            "diameter": 2.0,
            "quantum_eff": 0.7,
            "throughput": 0.05,
            "wl_min": 4.0,
            "wl_max": 18.5,
            "spec_res": 20.0,
            "baseline": 20.0,
            "bl_min": 10.0,
            "bl_max": 100.0,
            "ratio": 6.0,
        }
    )
    other: dict[str, Any] = field(default_factory=lambda: {"image_size": 256, "wl_optimal": 15.0})

    def set_scenario(self, name: str):
        if name != "baseline":
            raise ValueError("Standalone demo currently supports the baseline scenario only")

    def set_manual(self, **kwargs):
        for key, value in kwargs.items():
            if key in self.array:
                self.array[key] = value
            elif key in self.other:
                self.other[key] = value
            else:
                self.array[key] = value


class MockTransmissionMap:
    def __init__(self, inst_data, options_array, options_other):
        self.inst = inst_data
        self.array = options_array
        self.other = options_other

    def transmission_map(self, map_selection, hfov=None, image_size=None):
        hfov = self.inst["hfov"] if hfov is None else hfov
        image_size = self.other["image_size"] if image_size is None else image_size

        wl_bins = np.atleast_1d(self.inst["wl_bins"]).reshape(-1, 1, 1)
        hfov_arr = np.atleast_1d(hfov).reshape(-1, 1, 1)
        angle = np.linspace(-1.0, 1.0, image_size)
        alpha = np.tile(angle, (image_size, 1)) * hfov_arr
        beta = np.tile(angle, (image_size, 1)).T * hfov_arr

        L = self.inst["bl"] / 2.0
        ratio = self.array.get("ratio", 6.0)
        tm1 = tm2 = tm3 = tm4 = tm_chop = None
        if "tm1" in map_selection:
            tm1 = np.cos(2 * np.pi * L * alpha / wl_bins) ** 2 * np.cos(
                2 * ratio * np.pi * L * beta / wl_bins - np.pi / 4
            ) ** 2
        if "tm2" in map_selection:
            tm2 = np.cos(2 * np.pi * L * alpha / wl_bins) ** 2 * np.cos(
                2 * ratio * np.pi * L * beta / wl_bins + np.pi / 4
            ) ** 2
        if "tm3" in map_selection:
            tm3 = np.sin(2 * np.pi * L * alpha / wl_bins) ** 2 * np.cos(
                2 * ratio * np.pi * L * beta / wl_bins - np.pi / 4
            ) ** 2
        if "tm4" in map_selection:
            tm4 = np.sin(2 * np.pi * L * alpha / wl_bins) ** 2 * np.cos(
                2 * ratio * np.pi * L * beta / wl_bins + np.pi / 4
            ) ** 2
        if "tm_chop" in map_selection:
            if tm3 is not None and tm4 is not None:
                tm_chop = tm3 - tm4
            else:
                tm_chop = np.sin(2 * np.pi * L * alpha / wl_bins) ** 2 * np.sin(
                    4 * ratio * np.pi * L * beta / wl_bins
                )
        return tm1, tm2, tm3, tm4, tm_chop


class MockBus:
    def __init__(self):
        self.data = SimpleNamespace(options=MockOptions(), inst={}, single={})
        self.inst = {}


def apply_options(bus: MockBus):
    bus.data.inst["bl"] = bus.data.options.array["baseline"]
    diameter = bus.data.options.array["diameter"]
    bus.data.inst["telescope_area"] = 4.0 * np.pi * (diameter / 2.0) ** 2
    bus.data.inst["eff_tot"] = (
        bus.data.options.array["quantum_eff"] * bus.data.options.array["throughput"]
    )

    wl_bins, wl_widths, wl_edges = get_wl_bins_const_spec_res(
        bus.data.options.array["wl_min"],
        bus.data.options.array["wl_max"],
        bus.data.options.array["spec_res"],
    )
    bus.data.inst["wl_bins"] = wl_bins
    bus.data.inst["wl_bin_widths"] = wl_widths
    bus.data.inst["wl_bin_edges"] = wl_edges

    bus.data.inst["hfov"] = wl_bins / (2.0 * diameter)
    bus.data.inst["hfov_mas"] = bus.data.inst["hfov"] * (3600000.0 * 180.0) / np.pi
    image_size = bus.data.options.other["image_size"]
    bus.data.inst["rad_pix"] = (2.0 * bus.data.inst["hfov"]) / image_size
    bus.data.inst["mas_pix"] = (2.0 * bus.data.inst["hfov_mas"]) / image_size

    x_map = np.tile(np.arange(image_size), (image_size, 1))
    r_square_map = (x_map - (image_size - 1) / 2.0) ** 2
    r_square_map += (x_map.T - (image_size - 1) / 2.0) ** 2
    bus.data.inst["radius_map"] = np.sqrt(r_square_map)
    bus.inst["transm"] = MockTransmissionMap(
        bus.data.inst, bus.data.options.array, bus.data.options.other
    )


# ---------------------------------------------------------------------------
# Communication hub and backend
# ---------------------------------------------------------------------------


class DataHub:
    """Named-data communication hub used by all modules."""

    def __init__(self):
        self._data: dict[str, Any] = {}

    def set(self, key: str, value: Any):
        self._data[key] = value

    def update(self, values: dict[str, Any]):
        for key, value in values.items():
            self.set(key, value)

    def get(self, key: str):
        if key not in self._data:
            raise KeyError(f"DataHub missing required key: {key}")
        return self._data[key]

    def has(self, key: str) -> bool:
        return key in self._data


class PipelineBackend:
    """Runs modules and publishes each module output into DataHub."""

    def __init__(self, hub: DataHub):
        self.hub = hub

    def run(self, modules: Iterable["PipelineModule"]):
        for module in modules:
            module.validate_inputs(self.hub)
            print(f"[{module.name}] running")
            outputs = module.run(self.hub)
            if not isinstance(outputs, dict):
                raise TypeError(f"{module.name}.run() must return a dict of outputs")
            self.hub.update(outputs)
            module.validate_outputs(self.hub)
            print(f"[{module.name}] published {len(outputs)} output item(s)")


class PipelineModule:
    name = "MODULE"
    input_keys: tuple[str, ...] = ()
    output_keys: tuple[str, ...] = ()

    def validate_inputs(self, hub: DataHub):
        for key in self.input_keys:
            hub.get(key)

    def validate_outputs(self, hub: DataHub):
        missing = [key for key in self.output_keys if not hub.has(key)]
        if missing:
            raise KeyError(f"{self.name} did not publish required outputs: {missing}")


# ---------------------------------------------------------------------------
# OSM: target model
# ---------------------------------------------------------------------------


class TargetSimulationModule(PipelineModule):
    name = "OSM"
    input_keys = ("config", "dir0")
    output_keys = (
        "osm.bus",
        "osm.planet_fgamma",
        "osm.star_fgamma",
        "osm.map_lz",
        "osm.map_ez",
        "osm.map_star",
        "osm.ap",
        "osm.transm",
    )

    def run(self, hub: DataHub):
        data_in = hub.get("config")
        dir0 = hub.get("dir0")

        bus = MockBus()
        bus.data.options.set_scenario("baseline")
        bus.data.options.set_manual(
            diameter=data_in["instrument"]["D_t"],
            baseline=data_in["array"]["baseline"],
            wl_max=data_in["instrument"]["wavelen_max"],
            wl_min=data_in["instrument"]["wavelen_min"],
            spec_res=data_in["instrument"]["spec_res"],
            image_size=data_in["npix"],
        )
        apply_options(bus)

        star_cfg = data_in["target"]["star"]
        planet_cfg = data_in["target"]["planet"]
        bus.data.single["temp_s"] = star_cfg["temperature"]
        bus.data.single["radius_s"] = star_cfg["radius"]
        bus.data.single["distance_s"] = star_cfg["distance"]
        bus.data.single["lat"] = star_cfg["galatic_lat"]
        bus.data.single["z"] = data_in["background"]["exozodi"]
        bus.data.single["angsep"] = planet_cfg["ang_sep"]
        bus.data.single["angpa"] = planet_cfg["ang_pa"]
        bus.data.single["l_sun"] = (
            bus.data.single["radius_s"] ** 2 * (bus.data.single["temp_s"] / 5780.0) ** 4
        )
        bus.data.single["temp_p"] = planet_cfg["temperature"]
        bus.data.single["radius_p"] = planet_cfg["radius"]

        wl_bins = bus.data.inst["wl_bins"]
        wl_widths = bus.data.inst["wl_bin_widths"]
        image_size = bus.data.options.other["image_size"]

        print("  aperture diameter: {:.2f} m".format(bus.data.options.array["diameter"]))
        print("  baseline: {:.2f} m".format(bus.data.options.array["baseline"]))
        print("  eff_tot: {:.5f}".format(bus.data.inst["eff_tot"]))
        print("  spectral bins: {}".format(len(wl_bins)))

        planet_flux = black_body(
            mode="planet",
            bins=wl_bins,
            width=wl_widths,
            temp=bus.data.single["temp_p"],
            radius=bus.data.single["radius_p"],
            distance=bus.data.single["distance_s"],
        )
        planet_fgamma = planet_flux / wl_widths

        ap = np.where(bus.data.inst["radius_map"] <= image_size / 2.0, 1, 0)
        long = 3.0 / 4.0 * np.pi
        lat = bus.data.single["lat"]
        b_tot = black_body("wavelength", wl_bins, wl_widths, 265.0) + 0.22 * black_body(
            "wavelength", wl_bins, wl_widths, 5777.0
        ) * (0.00465047 / 1.5) ** 2
        lz_flux_sr = 4e-8 * b_tot * np.sqrt(
            np.pi
            / np.arccos(np.cos(long) * np.cos(lat))
            / (
                np.sin(lat) ** 2
                + (0.6 * (wl_bins / 11e-6) ** (-0.4) * np.cos(lat)) ** 2
            )
        )
        lz_flux = lz_flux_sr * (np.pi * bus.data.inst["hfov"] ** 2)
        lz_fgamma = lz_flux / wl_widths
        map_lz = np.reshape(lz_fgamma, (-1, 1, 1)) * ap / ap.sum()

        image_size_star = 50
        radius_s = bus.data.single["radius_s"]
        distance_s = bus.data.single["distance_s"]
        temp_s = bus.data.single["temp_s"]
        Rs_au = 0.00465047 * radius_s
        Rs_mas = float(Rs_au / distance_s)
        bus.data.single["Rs_mas"] = Rs_mas
        bus.data.single["Rs_rad"] = Rs_mas / (3600.0 * 180.0) * np.pi
        bus.data.single["image_size_star"] = image_size_star

        star_flux = black_body(
            mode="star",
            bins=wl_bins,
            width=wl_widths,
            temp=temp_s,
            radius=radius_s,
            distance=distance_s,
        )
        star_fgamma = star_flux / wl_widths

        x_map = np.tile(np.arange(image_size_star), (image_size_star, 1))
        r_square_map = (x_map - (image_size_star - 1) / 2.0) ** 2
        r_square_map += (x_map.T - (image_size_star - 1) / 2.0) ** 2
        star_px = np.where(r_square_map < (image_size_star / 2.0) ** 2, 1, 0)
        map_star = np.reshape(star_fgamma, (-1, 1, 1)) * star_px / star_px.sum()

        mas_pix = np.array([bus.data.inst["mas_pix"]])
        if mas_pix.shape[-1] > 1:
            mas_pix = np.reshape(mas_pix, (mas_pix.shape[-1], 1, 1))
        rad_pix = np.array([bus.data.inst["rad_pix"]])
        if rad_pix.shape[-1] > 1:
            rad_pix = np.reshape(rad_pix, (rad_pix.shape[-1], 1, 1))
        au_pix = mas_pix / 1e3 * distance_s
        r_au = bus.data.inst["radius_map"] * au_pix
        l_sun = bus.data.single["l_sun"]
        r_cond = (r_au >= 0.034422617777777775 * np.sqrt(l_sun)) & (
            r_au <= image_size / 2.0 * au_pix
        )
        temp_map = np.where(r_cond, 278.3 * (l_sun**0.25) / np.sqrt(r_au), 0.0)
        sigma = np.where(r_cond, 7.11889e-8 * bus.data.single["z"] * (r_au / np.sqrt(l_sun)) ** (-0.34), 0.0)

        wl_bins_3d = np.reshape(wl_bins, (-1, 1, 1))
        wl_widths_3d = np.reshape(wl_widths, (-1, 1, 1))
        map_ez = (
            black_body("wavelength", wl_bins_3d, wl_widths_3d, temp_map)
            * sigma
            * rad_pix**2
            / wl_widths_3d
            * ap
        )
        ez_fgamma = map_ez.sum(axis=(-2, -1))

        out_img = Path(dir0) / "output_image"
        plt.figure()
        plt.plot(wl_bins * 1e6, star_fgamma / 1e6, label="star")
        plt.plot(wl_bins * 1e6, lz_fgamma / 1e6, label="local zodi")
        plt.plot(wl_bins * 1e6, ez_fgamma / 1e6, label="exozodi")
        plt.plot(wl_bins * 1e6, planet_fgamma / 1e6, label="planet")
        plt.xlabel(r"$\lambda$ ($\mu$m)")
        plt.ylabel(r"input signal (ph s$^{-1}$ m$^{-2}$ $\mu$m$^{-1}$)")
        plt.yscale("log")
        plt.grid()
        plt.ylim(1e-3, 1e10)
        plt.xlim(bus.data.options.array["wl_min"], bus.data.options.array["wl_max"])
        plt.legend()
        plt.savefig(out_img / "01_target_spectrum.png")
        plt.close()

        dist_map = map_lz + map_ez
        star_index = image_size // 2
        dist_map[:, star_index, star_index] += star_fgamma
        pix_scale = bus.data.inst["hfov_mas"] * 2.0 / image_size
        planet_index = star_index + np.array(
            [
                np.ceil(
                    bus.data.single["angsep"]
                    * 1000.0
                    * np.sin(np.deg2rad(bus.data.single["angpa"]))
                    / pix_scale
                ).astype(int),
                np.ceil(
                    bus.data.single["angsep"]
                    * 1000.0
                    * np.cos(np.deg2rad(bus.data.single["angpa"]))
                    / pix_scale
                ).astype(int),
            ]
        )
        for i in range(len(planet_index[0])):
            y_idx = np.clip(planet_index[0, i], 0, image_size - 1)
            x_idx = np.clip(planet_index[1, i], 0, image_size - 1)
            dist_map[i, y_idx, x_idx] += planet_fgamma[i]
        dist_map /= 1e6

        tt = np.where(ap, dist_map, np.nan)
        plot_map_in_first_and_last_wave(
            bus,
            data_plot=[tt[0, :], tt[-1, :]],
            vmax=np.nanmax(tt),
            vmin=max(np.nanmin(tt), 1e-300),
            title="Brightness distribution of star/planet/zodi system",
            rmas_list=bus.data.inst["hfov_mas"],
            log_plot=True,
            label_cb=r"ph s$^{-1}$ m$^{-2}\mu$m$^{-1}$",
            save_fn=out_img / "02_target_brightness_distribution.png",
        )

        return {
            "osm.bus": bus,
            "osm.planet_fgamma": planet_fgamma,
            "osm.star_fgamma": star_fgamma,
            "osm.map_lz": map_lz,
            "osm.map_ez": map_ez,
            "osm.map_star": map_star,
            "osm.ap": ap,
            "osm.transm": bus.inst["transm"],
        }


# ---------------------------------------------------------------------------
# HCSCM: sampling configuration
# ---------------------------------------------------------------------------


class SamplingConfigModule(PipelineModule):
    name = "HCSCM"
    input_keys = ("config", "osm.bus")
    output_keys = (
        "hcscm.phi_n",
        "hcscm.integration_time",
        "hcscm.phi_lin",
        "hcscm.aperture_positions",
    )

    def run(self, hub: DataHub):
        data_in = hub.get("config")
        bus = hub.get("osm.bus")
        phi_n = int(data_in["array"]["phi_n"])
        integration_time = float(data_in["array"]["integration_t"]) * 3600.0
        phi_lin = np.linspace(0.0, 2.0 * np.pi, phi_n, endpoint=False)

        L = bus.data.inst["bl"] / 2.0
        q = bus.data.options.array.get("ratio", 6.0)
        base_xy = np.array([[L, q * L], [L, -q * L], [-L, -q * L], [-L, q * L]])
        aperture_positions = np.zeros((phi_n, 4, 2))
        for idx, phi in enumerate(phi_lin):
            rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            aperture_positions[idx] = base_xy @ rot.T

        return {
            "hcscm.phi_n": phi_n,
            "hcscm.integration_time": integration_time,
            "hcscm.phi_lin": phi_lin,
            "hcscm.aperture_positions": aperture_positions,
        }


# ---------------------------------------------------------------------------
# HCDM: detector sampling model
# ---------------------------------------------------------------------------


class DetectionSimulationModule(PipelineModule):
    name = "HCDM"
    input_keys = (
        "config",
        "dir0",
        "osm.bus",
        "osm.map_lz",
        "osm.map_ez",
        "osm.map_star",
        "osm.planet_fgamma",
        "osm.star_fgamma",
        "osm.transm",
        "hcscm.phi_n",
        "hcscm.phi_lin",
        "hcscm.integration_time",
        "hcscm.aperture_positions",
    )
    output_keys = (
        "hcdm.p3_t_rand",
        "hcdm.p4_t_rand",
        "hcdm.background3_t_rand",
        "hcdm.background4_t_rand",
        "hcdm.snr_spec",
        "hcdm.snr_total",
        "hcdm.detector_data",
    )

    def run(self, hub: DataHub):
        data_in = hub.get("config")
        dir0 = Path(hub.get("dir0"))
        bus = hub.get("osm.bus")
        map_lz = hub.get("osm.map_lz")
        map_ez = hub.get("osm.map_ez")
        map_star = hub.get("osm.map_star")
        planet_fgamma = hub.get("osm.planet_fgamma")
        star_fgamma = hub.get("osm.star_fgamma")
        phi_n = hub.get("hcscm.phi_n")
        phi_lin = hub.get("hcscm.phi_lin")
        integration_time = hub.get("hcscm.integration_time")

        piston_mode = data_in["instrument"].get("piston_mode", "random")
        raw_piston_rms = data_in["instrument"].get("piston_rms", 50e-9)
        piston_rms = float(raw_piston_rms[0]) if isinstance(raw_piston_rms, (list, tuple, np.ndarray)) else float(raw_piston_rms)

        if piston_mode == "relative":
            pistons_sample = np.array([0.0, 0.0, 0.0, piston_rms])
        else:
            np.random.seed(101)
            pistons_sample = np.random.normal(0.0, piston_rms, 4)
        print("  piston mode: {}, rms/opd: {:.3g} m".format(piston_mode, piston_rms))

        L_val = bus.data.inst["bl"] / 2.0
        q_val = bus.data.options.array.get("ratio", 6.0)
        transm = hub.get("osm.transm")
        _, _, t3_map_ideal, t4_map_ideal, _ = transm.transmission_map(
            map_selection=["tm3", "tm4"],
            hfov=bus.data.inst["hfov"],
            image_size=bus.data.options.other["image_size"],
        )

        t3_map = np.zeros_like(t3_map_ideal)
        t4_map = np.zeros_like(t4_map_ideal)
        img_sz_y, img_sz_x = t3_map_ideal.shape[1], t3_map_ideal.shape[2]
        for w_idx, wl in enumerate(bus.data.inst["wl_bins"]):
            hfov_val = bus.data.inst["hfov"][w_idx]
            x_grid = np.linspace(-hfov_val, hfov_val, img_sz_x)
            y_grid = np.linspace(-hfov_val, hfov_val, img_sz_y)
            alpha_m, beta_m = np.meshgrid(x_grid, y_grid)
            t3_map[w_idx], t4_map[w_idx] = get_perturbed_transmission(
                alpha_m, beta_m, wl, L_val, q_val, pistons_sample
            )

        out_img = dir0 / "output_image"
        wl_index = min(22, len(bus.data.inst["wl_bins"]) - 1)
        plot_map_transmission(
            [t3_map[wl_index], t4_map[wl_index], t3_map[wl_index] - t4_map[wl_index]],
            vmax=1,
            vmin=-1,
            title=r"Perturbed transmission, $\lambda$={:.1f}$\mu$m".format(
                bus.data.inst["wl_bins"][wl_index] * 1e6
            ),
            rmas=bus.data.inst["hfov_mas"][wl_index],
            label_cb="norm.",
            axtitle=["mode 3", "mode 4", "chop"],
            save_fn=out_img / "03_transmission_map.png",
        )

        _, _, ts3_map_ideal, ts4_map_ideal, _ = transm.transmission_map(
            map_selection=["tm3", "tm4"],
            hfov=bus.data.single["Rs_rad"],
            image_size=bus.data.single["image_size_star"],
        )
        ts3_map = np.zeros_like(ts3_map_ideal)
        ts4_map = np.zeros_like(ts4_map_ideal)
        x_grid_s = np.linspace(-bus.data.single["Rs_rad"], bus.data.single["Rs_rad"], ts3_map.shape[2])
        y_grid_s = np.linspace(-bus.data.single["Rs_rad"], bus.data.single["Rs_rad"], ts3_map.shape[1])
        alpha_ms, beta_ms = np.meshgrid(x_grid_s, y_grid_s)
        for w_idx, wl in enumerate(bus.data.inst["wl_bins"]):
            ts3_map[w_idx], ts4_map[w_idx] = get_perturbed_transmission(
                alpha_ms, beta_ms, wl, L_val, q_val, pistons_sample
            )

        plot_map_transmission(
            [ts3_map[wl_index], ts4_map[wl_index], ts3_map[wl_index] - ts4_map[wl_index]],
            vmax=np.max(ts3_map[wl_index]),
            vmin=-np.max(ts3_map[wl_index]),
            title=r"Stellar transmission, $\lambda$={:.1f}$\mu$m".format(
                bus.data.inst["wl_bins"][wl_index] * 1e6
            ),
            rmas=bus.data.single["Rs_mas"],
            label_cb="norm.",
            axtitle=["mode 3", "mode 4", "chop"],
            save_fn=out_img / "04_transmission_map_star.png",
        )

        wl_widths = bus.data.inst["wl_bin_widths"]
        telescope_area = bus.data.inst["telescope_area"]
        lz3 = (map_lz * t3_map).sum(axis=(-2, -1)) * telescope_area * wl_widths
        lz4 = (map_lz * t4_map).sum(axis=(-2, -1)) * telescope_area * wl_widths
        ez3 = (map_ez * t3_map).sum(axis=(-2, -1)) * telescope_area * wl_widths
        ez4 = (map_ez * t4_map).sum(axis=(-2, -1)) * telescope_area * wl_widths
        sl3 = (map_star * ts3_map).sum(axis=(-2, -1)) * telescope_area * wl_widths
        sl4 = (map_star * ts4_map).sum(axis=(-2, -1)) * telescope_area * wl_widths

        ideal_sl3 = (map_star * ts3_map_ideal).sum(axis=(-2, -1)) * telescope_area * wl_widths
        mean_null_ideal = np.mean(ideal_sl3 / (star_fgamma * telescope_area * wl_widths))
        mean_null_perturbed = np.mean(sl3 / (star_fgamma * telescope_area * wl_widths))
        print("  mean null depth ideal: {:.3e}".format(mean_null_ideal))
        print("  mean null depth perturbed: {:.3e}".format(mean_null_perturbed))

        tc3 = np.zeros((len(bus.data.inst["wl_bins"]), 360))
        tc4 = np.zeros_like(tc3)
        angsep_rad = bus.data.single["angsep"] / (3600.0 * 180.0) * np.pi
        phi_lin_temp = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False) - np.deg2rad(
            bus.data.single["angpa"]
        )
        for w_idx, wl in enumerate(bus.data.inst["wl_bins"]):
            tc3[w_idx, :], tc4[w_idx, :] = get_perturbed_transmission(
                angsep_rad * np.cos(phi_lin_temp),
                angsep_rad * np.sin(phi_lin_temp),
                wl,
                L_val,
                q_val,
                pistons_sample,
            )

        transm_eff = np.sqrt(((tc3 - tc4) ** 2).mean(axis=-1))
        transm_noise = np.sqrt((tc4**2).mean(axis=-1))
        noise_bg_universe = ez3.copy()
        noise_bg_star = np.sum([lz3, sl3], axis=0)
        noise_bg = (noise_bg_star + noise_bg_universe) * integration_time * bus.data.inst["eff_tot"]
        flux_planet = (
            planet_fgamma
            * transm_eff
            * telescope_area
            * wl_widths
            * integration_time
            * bus.data.inst["eff_tot"]
        )
        noise_planet = (
            planet_fgamma
            * transm_noise
            * telescope_area
            * wl_widths
            * integration_time
            * bus.data.inst["eff_tot"]
        )
        noise = (noise_bg + noise_planet) * 2.0
        snr_spec = np.sqrt(flux_planet**2 / noise)
        snr_total = float(np.sqrt((snr_spec**2).sum()))

        wl_b = bus.data.inst["wl_bins"] * 1e6
        plt.figure()
        plt.step(wl_b, flux_planet / integration_time, where="mid", color="r", label="Planet")
        plt.step(wl_b, noise / integration_time, where="mid", color="black", label="Noise")
        plt.yscale("log")
        plt.xlabel(r"$\lambda$ ($\mu$m)")
        plt.ylabel(r"Detected signal (e$^-$ s$^{-1}$ bin$^{-1}$)")
        plt.legend()
        plt.grid()
        plt.savefig(out_img / "05_average_detected_spectrum.png")
        plt.close()

        plt.figure()
        plt.step(wl_b, snr_spec, where="mid", label=f"Total SNR: {snr_total:.2f}")
        plt.yscale("log")
        plt.xlabel(r"$\lambda$ ($\mu$m)")
        plt.ylabel("SNR per bin")
        plt.legend(loc="lower right")
        plt.grid()
        plt.savefig(out_img / "06_planet_detection_snr.png")
        plt.close()

        tc3_t = np.zeros((len(bus.data.inst["wl_bins"]), phi_n))
        tc4_t = np.zeros_like(tc3_t)
        d_alpha_t = angsep_rad * np.cos(phi_lin - np.deg2rad(bus.data.single["angpa"]))
        d_beta_t = angsep_rad * np.sin(phi_lin - np.deg2rad(bus.data.single["angpa"]))

        np.random.seed(42)
        for t_step in range(phi_n):
            if piston_mode == "relative":
                dynamic_pistons = np.array([0.0, 0.0, 0.0, piston_rms])
            else:
                dynamic_pistons = np.random.normal(0.0, piston_rms, 4)
            for w_idx, wl in enumerate(bus.data.inst["wl_bins"]):
                tc3_t[w_idx, t_step], tc4_t[w_idx, t_step] = get_perturbed_transmission(
                    d_alpha_t[t_step], d_beta_t[t_step], wl, L_val, q_val, dynamic_pistons
                )

        planet_fgamma_tmp = np.reshape(planet_fgamma, (-1, 1))
        wl_bin_w = np.reshape(wl_widths, (-1, 1))
        p3 = np.reshape(planet_fgamma_tmp * tc3_t * wl_bin_w * telescope_area, (-1, 1, phi_n))
        p4 = np.reshape(planet_fgamma_tmp * tc4_t * wl_bin_w * telescope_area, (-1, 1, phi_n))

        int_1t = integration_time / phi_n
        lz3_t_rand, lz4_t_rand = cal_2(bus, lz3, lz4, phi_n=phi_n, int_1t=int_1t, mark_poisson=True)
        ez3_t_rand, ez4_t_rand = cal_2(bus, ez3, ez4, phi_n=phi_n, int_1t=int_1t, mark_poisson=True)

        sl3_fluct = np.zeros((len(sl3), phi_n))
        sl4_fluct = np.zeros_like(sl3_fluct)
        for t_step in range(phi_n):
            if piston_mode == "relative":
                dyn_pistons_star = np.array([0.0, 0.0, 0.0, piston_rms])
            else:
                dyn_pistons_star = np.random.normal(0.0, piston_rms, 4)
            for w_idx, wl in enumerate(bus.data.inst["wl_bins"]):
                T3_s, T4_s = get_perturbed_transmission(
                    alpha_ms, beta_ms, wl, L_val, q_val, dyn_pistons_star
                )
                sl3_fluct[w_idx, t_step] = (map_star[w_idx] * T3_s).sum() * telescope_area * wl_widths[w_idx]
                sl4_fluct[w_idx, t_step] = (map_star[w_idx] * T4_s).sum() * telescope_area * wl_widths[w_idx]

        sl3_t_rand, sl4_t_rand = cal_2(
            bus,
            np.reshape(sl3_fluct, (-1, 1, phi_n)),
            np.reshape(sl4_fluct, (-1, 1, phi_n)),
            phi_n=phi_n,
            int_1t=int_1t,
            mark_poisson=True,
        )
        p3_t_rand, p4_t_rand = cal_2(bus, p3, p4, phi_n=phi_n, int_1t=int_1t, mark_poisson=True)
        background3_t_rand = lz3_t_rand + ez3_t_rand + sl3_t_rand
        background4_t_rand = lz4_t_rand + ez4_t_rand + sl4_t_rand

        dd_plot = [background3_t_rand - background4_t_rand, p3_t_rand - p4_t_rand]
        n_wl = len(dd_plot[0])
        ncols = 4
        nrows = int(np.ceil(n_wl / ncols))
        fig, ax = plt.subplots(nrows, ncols, figsize=(18, 2.0 * nrows), constrained_layout=True)
        ax = np.atleast_1d(ax).reshape(nrows, ncols)
        phi_deg = np.rad2deg(phi_lin)
        for idx in range(n_wl):
            i, j = divmod(idx, ncols)
            ax[i, j].plot(phi_deg, dd_plot[0][idx, 0, :], label="background")
            ax[i, j].plot(phi_deg, dd_plot[1][idx, 0, :], label="planet")
            ax[i, j].set_ylim(-1000, 1000)
            ax[i, j].set_title("{:d}, {:.1f} um".format(idx, bus.data.inst["wl_bins"][idx] * 1e6))
        for idx in range(n_wl, nrows * ncols):
            i, j = divmod(idx, ncols)
            fig.delaxes(ax[i, j])
        plt.savefig(out_img / "07_scientific_data.png")
        plt.close(fig)

        detector_data = {
            "wl_bins_um": bus.data.inst["wl_bins"] * 1e6,
            "background3_t_rand": background3_t_rand,
            "background4_t_rand": background4_t_rand,
            "p3_t_rand": p3_t_rand,
            "p4_t_rand": p4_t_rand,
            "snr_spec": snr_spec,
            "snr_total": snr_total,
        }
        np.savez(dir0 / "data" / "scientific_data.npz", **detector_data)

        return {
            "hcdm.p3_t_rand": p3_t_rand,
            "hcdm.p4_t_rand": p4_t_rand,
            "hcdm.background3_t_rand": background3_t_rand,
            "hcdm.background4_t_rand": background4_t_rand,
            "hcdm.snr_spec": snr_spec,
            "hcdm.snr_total": snr_total,
            "hcdm.detector_data": detector_data,
        }


# ---------------------------------------------------------------------------
# HCCM: data processing
# ---------------------------------------------------------------------------


class DataProcessingModule(PipelineModule):
    name = "HCCM"
    input_keys = (
        "dir0",
        "osm.bus",
        "hcscm.phi_n",
        "hcscm.phi_lin",
        "hcdm.p3_t_rand",
        "hcdm.p4_t_rand",
        "hcdm.background3_t_rand",
        "hcdm.background4_t_rand",
    )
    output_keys = ("hccm.reconstruction", "hccm.dif_mas")

    def run(self, hub: DataHub):
        dir0 = Path(hub.get("dir0"))
        bus = hub.get("osm.bus")
        phi_n = hub.get("hcscm.phi_n")
        phi_lin = hub.get("hcscm.phi_lin")
        p3_t_rand = hub.get("hcdm.p3_t_rand")
        p4_t_rand = hub.get("hcdm.p4_t_rand")
        background3_t_rand = hub.get("hcdm.background3_t_rand")
        background4_t_rand = hub.get("hcdm.background4_t_rand")

        L_val = bus.data.inst["bl"] / 2.0
        q_val = bus.data.options.array.get("ratio", 6.0)
        n_pick = min(25, len(bus.data.inst["wl_bins"]))
        wl_pick = np.arange(len(bus.data.inst["wl_bins"]) - n_pick, len(bus.data.inst["wl_bins"]))
        ones = np.reshape(np.ones_like(bus.data.inst["hfov"][wl_pick]), (-1, 1, 1))
        wl_bins = np.reshape(bus.data.inst["wl_bins"][wl_pick], (-1, 1, 1))

        image_size = 128
        x_st, y_st, mas_rng = 20, 20, 100
        x = np.deg2rad(np.linspace(x_st, x_st + mas_rng, image_size) / 1e3 / 3600.0)
        y = np.deg2rad(np.linspace(y_st, y_st + mas_rng, image_size) / 1e3 / 3600.0)
        alpha0, beta0 = np.meshgrid(x, y)

        tm_chp = []
        pos = np.array([alpha0.flatten(), beta0.flatten()]).T
        phi_4ac_idx = np.mod(np.arange(0, phi_n, 3, dtype=int), phi_n)
        for phi_rot in phi_lin[phi_4ac_idx]:
            temp = rotate_points(pos, np.rad2deg(phi_rot))
            alpha = np.reshape(temp[:, 0], (image_size, image_size)) * ones
            beta = np.reshape(temp[:, 1], (image_size, image_size)) * ones
            tm3 = np.sin(2 * np.pi * L_val * alpha / wl_bins) ** 2 * np.cos(
                2 * q_val * np.pi * L_val * beta / wl_bins - np.pi / 4
            ) ** 2
            tm4 = np.sin(2 * np.pi * L_val * alpha / wl_bins) ** 2 * np.cos(
                2 * q_val * np.pi * L_val * beta / wl_bins + np.pi / 4
            ) ** 2
            tm_chp.append(tm4 - tm3)
        tm_chp = np.array(tm_chp)

        dd_all = (
            (p3_t_rand - p4_t_rand)[wl_pick, :, :][:, :, phi_4ac_idx]
            + (background3_t_rand - background4_t_rand)[wl_pick, :, :][:, :, phi_4ac_idx]
        )

        ac = np.zeros([len(wl_pick), image_size, image_size])
        for i in range(len(wl_pick)):
            ac[i, :] = np.dot(tm_chp[:, i, :, :].T, dd_all[i, 0, :]).T
        acsum = np.sum(ac, axis=0)

        threshold = np.max(acsum) * 0.9
        region = np.where(acsum >= threshold, acsum, 0.0)
        w = np.sum(region)
        xx, yy = np.meshgrid(x, y)
        if w == 0:
            max_y, max_x = np.unravel_index(np.argmax(acsum), acsum.shape)
            x_c, y_c = xx[max_y, max_x], yy[max_y, max_x]
        else:
            x_c = np.sum(xx * region) / w
            y_c = np.sum(yy * region) / w

        true_pos = bus.data.single["angsep"] * 1e3 * np.array(
            [
                np.cos(np.deg2rad(bus.data.single["angpa"])),
                np.sin(np.deg2rad(bus.data.single["angpa"])),
            ]
        )
        rec_pos = np.rad2deg([x_c, y_c]) * 3600.0 * 1e3
        dif_mas = float(np.sqrt(np.sum((true_pos - rec_pos) ** 2)))

        plt.figure()
        plt.imshow(acsum, extent=(x_st, x_st + mas_rng, y_st, y_st + mas_rng))
        plt.xlabel(r"$\Delta$RA (mas)")
        plt.ylabel(r"$\Delta$Dec (mas)")
        plt.title("Planet position reconstruction")
        plt.scatter(true_pos[0], true_pos[1], c="red", s=15, label="Actual")
        plt.scatter(rec_pos[0], rec_pos[1], c="blue", s=15, label="Reconstructed")
        plt.legend()
        plt.savefig(dir0 / "output_image" / "08_planet_position_reconstruction.png")
        plt.close()

        reconstruction = {
            "wl_bins_um": bus.data.inst["wl_bins"] * 1e6,
            "acsum": acsum,
            "true_planet_pos_xy_mas": true_pos,
            "masscenter_xy_mas": rec_pos,
            "dif_mas": dif_mas,
        }
        np.savez(dir0 / "data" / "auto-correlation_reconstruction.npz", **reconstruction)
        print("  reconstruction error: {:.3f} mas".format(dif_mas))
        return {"hccm.reconstruction": reconstruction, "hccm.dif_mas": dif_mas}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def nulling_main(dir0, data_in):
    base_dir = ensure_output_dirs(dir0)
    hub = DataHub()
    hub.set("config", data_in)
    hub.set("dir0", str(base_dir))

    modules = [
        TargetSimulationModule(),
        SamplingConfigModule(),
        DetectionSimulationModule(),
        DataProcessingModule(),
    ]
    backend = PipelineBackend(hub)
    backend.run(modules)

    print("=== standalone nulling pipeline complete ===")
    print("Total SNR: {:.2f}".format(hub.get("hcdm.snr_total")))
    print("Position error: {:.3f} mas".format(hub.get("hccm.dif_mas")))
    return hub


def run_from_config(config_fn="nulling_config_indep.yml"):
    import os
    import yaml

    with open(config_fn, "r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    mode = str(data.get("mode", "nulling")).lower()
    if mode != "nulling":
        raise ValueError("Standalone indep runner supports only mode: Nulling")

    dir0 = Path(os.getcwd()) / "nulling"
    return nulling_main(dir0, data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config_fn",
        help="input config file with .yml",
        default="nulling_config_indep.yml",
    )
    args = parser.parse_args()
    run_from_config(args.config_fn)
