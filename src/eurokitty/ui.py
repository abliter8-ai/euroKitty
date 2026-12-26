"""Branded Rich terminal layout for euroKitty commands."""

from __future__ import annotations

from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from eurokitty import __version__
from eurokitty.banner import BADGE_COLS, BADGE_ROWS, render_hero_with_badge
from eurokitty.catalog import phase1_engines, phase2_engines
from eurokitty.clients import EndpointInfo
from eurokitty.detect import HardwareProfile, Phase2Notice, Recommendation
from eurokitty.engines.base import InstallPlan

BRAND_RED = "#FF093A"
AMBER = "#FFB020"
GREEN = "#22C55E"
MUTED = "#8E8E93"
BORDER = "#3F3F46"


def make_console() -> Console:
    return Console(highlight=False)


def _gpu_summary(hw: HardwareProfile) -> str:
    if hw.nvidia_gpus:
        return ", ".join(f"{g.name} ({g.vram_gib:.1f} GiB, {g.sm_tag})" for g in hw.nvidia_gpus)
    if hw.amd_gpus:
        return ", ".join(f"{g.name} ({g.arch}, {'APU' if g.is_apu else 'dGPU'})" for g in hw.amd_gpus)
    if hw.intel_gpus:
        return ", ".join(f"{g.name} (SYCL)" for g in hw.intel_gpus)
    if hw.apple_silicon:
        return f"{hw.apple_silicon.chip} ({hw.apple_silicon.unified_ram_gib:.0f} GiB unified)"
    return "CPU / Vulkan fallback"


def _build_spec_card(hw: HardwareProfile) -> Panel:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=f"bold {MUTED}", no_wrap=True)
    grid.add_column(style="white")
    grid.add_row("Host", f"{hw.os_name} · {hw.arch}")
    grid.add_row("Accelerator", _gpu_summary(hw))
    grid.add_row("Memory / Disk", f"{hw.ram_gib:.1f} GiB RAM · {hw.free_disk_gib:.1f} GiB free")
    grid.add_row("Profile", Text(hw.hardware_class, style=f"bold {BRAND_RED}"))
    grid.add_row("Showcase", Text("artifacts.abliter8.ai", style=MUTED))
    return Panel(
        grid,
        title=f"[bold {BRAND_RED}]euroKitty[/bold {BRAND_RED}] [white]v{__version__}[/white] [dim]· abliter8.ai[/dim]",
        subtitle="[dim]Mistral 5 NemoChonk-Nano 95B-A7B[/dim]",
        border_style=BRAND_RED,
        box=box.ROUNDED,
        padding=(1, 2),
    )


def render_detect(
    hw: HardwareProfile,
    recs: list[Recommendation],
    p2: list[Phase2Notice],
    *,
    show_banner: bool = True,
) -> None:
    console = make_console()
    card = _build_spec_card(hw)

    rendered_hero = False
    if show_banner and console.is_terminal:
        card_width = max(48, min(68, console.size.width - BADGE_COLS - 6))
        cap_con = Console(width=card_width, force_terminal=True, color_system="truecolor", highlight=False)
        with cap_con.capture() as cap:
            cap_con.print(card)
        card_lines = cap.get().rstrip("\n").splitlines()
        rendered_hero = render_hero_with_badge(
            card_lines,
            columns=console.size.width,
            cols=BADGE_COLS,
            rows=BADGE_ROWS,
        )

    if not rendered_hero:
        console.print(card)

    console.print()
    table = Table(
        title="[bold white]Recommended Phase 1 Paths[/bold white]",
        title_justify="left",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {MUTED}",
        expand=False,
    )
    table.add_column("Rank", justify="center", no_wrap=True)
    table.add_column("Engine", style="bold white", no_wrap=True)
    table.add_column("Quant", style=f"bold {AMBER}", no_wrap=True)
    table.add_column("Drafter", style="cyan", no_wrap=True)
    table.add_column("Notes", style="white")

    for rec in recs:
        rank_badge = (
            Text(f" #{rec.rank} ", style=f"bold white on {BRAND_RED}")
            if rec.rank == 1
            else Text(f"#{rec.rank}", style=MUTED)
        )
        table.add_row(rank_badge, rec.engine, rec.quant, rec.drafter_default or "—", rec.reason)
    console.print(table)

    if p2:
        p2_lines = []
        for notice in p2:
            line = Text()
            line.append(" PHASE 2 ", style=f"bold black on {AMBER}")
            line.append(f" {notice.title}: ", style="bold white")
            line.append(notice.reason, style=MUTED)
            p2_lines.append(line)
        body = Text("\n").join(p2_lines)
        console.print()
        console.print(
            Panel(
                body,
                title=f"[{MUTED}]Roadmap[/{MUTED}]",
                border_style=BORDER,
                box=box.ROUNDED,
            )
        )

    console.print(
        f"\n[bold {MUTED}]Next:[/bold {MUTED}] "
        "[white]eurokitty install --dry-run[/white]  [dim]·[/dim]  "
        "[white]eurokitty catalog[/white]  [dim]·[/dim]  "
        "[white]eurokitty connect omp --dry-run[/white]"
    )


def render_catalog(catalog: dict[str, Any], *, show_banner: bool = True) -> None:
    console = make_console()
    if show_banner and console.is_terminal:
        render_hero_with_badge(
            [
                f"euroKitty catalog v{catalog['schema_version']}",
                f"Updated {catalog['updated_at']} · abliter8.ai",
                "Verified Mistral 5 NemoChonk-Nano 95B-A7B matrix",
            ],
            columns=console.size.width,
            cols=18,
            rows=9,
        )

    p1 = Table(
        title=f"[bold {BRAND_RED}]Phase 1 Engines[/bold {BRAND_RED}] [dim](catalog v{catalog['schema_version']})[/dim]",
        title_justify="left",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {MUTED}",
    )
    p1.add_column("Engine", style="bold white", no_wrap=True)
    p1.add_column("Licence", style="cyan", no_wrap=True)
    p1.add_column("Quants", style=AMBER)
    p1.add_column("Vision", justify="center", no_wrap=True)
    p1.add_column("Ablation", no_wrap=True)
    p1.add_column("Summary")

    for name, info in phase1_engines(catalog).items():
        quants = ", ".join(info.get("supported_quants", []))
        vis = Text("yes", style=GREEN) if info.get("supports_vision") else Text("no", style=MUTED)
        ablit = info.get("ablation_mode", "none")
        p1.add_row(name, info["license"], quants, vis, ablit, info.get("summary", ""))
    console.print(p1)

    p2 = Table(
        title=f"[bold {AMBER}]Phase 2 Engines[/bold {AMBER}] [dim](upcoming)[/dim]",
        title_justify="left",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {MUTED}",
    )
    p2.add_column("Engine", style="bold white", no_wrap=True)
    p2.add_column("Status", style=AMBER, no_wrap=True)
    p2.add_column("Scope")
    for name, info in phase2_engines(catalog).items():
        p2.add_row(name, info.get("status", "phase2"), info.get("summary", ""))
    console.print()
    console.print(p2)


def render_install(plan: InstallPlan, result: dict[str, Any], *, show_banner: bool = True) -> None:
    del show_banner
    console = make_console()
    mode = "DRY RUN" if result["dry_run"] else "INSTALLED"
    badge_color = AMBER if result["dry_run"] else GREEN
    header = Text()
    header.append(f" {mode} ", style=f"bold black on {badge_color}")
    header.append(f"  euroKitty {mode}: {plan.engine} ({plan.quant})", style="bold white")
    console.print(Panel(header, border_style=BRAND_RED, box=box.ROUNDED))

    meta = Table.grid(padding=(0, 2))
    meta.add_column(style=f"bold {MUTED}", no_wrap=True)
    meta.add_column(style="white")
    meta.add_row("Prefix", plan.prefix)
    meta.add_row("Model ID", plan.serve.served_model_id)
    meta.add_row("Vision", "enabled" if plan.serve.vision_enabled else "disabled")
    meta.add_row("Launcher", result["serve_script_path"])
    if result.get("systemd_path"):
        meta.add_row("Systemd", str(result["systemd_path"]))
    console.print(meta)

    if plan.warnings:
        console.print()
        for warn in plan.warnings:
            console.print(f"[{AMBER}]![/{AMBER}] {warn}")

    if result["download_steps"]:
        dl_tbl = Table(title="Hugging Face Downloads", title_justify="left", box=box.SIMPLE, header_style=MUTED)
        dl_tbl.add_column("Command", style="white")
        for step in result["download_steps"]:
            dl_tbl.add_row(step)
        console.print(dl_tbl)

    if result["engine_steps"]:
        console.print(Panel("\n".join(result["engine_steps"]), title="Engine Setup", border_style=BORDER, box=box.ROUNDED))

    if result["post_steps"]:
        console.print(Panel("\n".join(result["post_steps"]), title="Post-Download Setup", border_style=BORDER, box=box.ROUNDED))

    if plan.license_notes:
        notes = "\n".join(f"• {n}" for n in plan.license_notes)
        console.print(Panel(notes, title="Upstream Licences", border_style=BORDER, box=box.ROUNDED))

    console.print(
        f"\n[bold {MUTED}]Next:[/bold {MUTED}] "
        f"[white]eurokitty serve --prefix {plan.prefix}[/white]  [dim]·[/dim]  "
        f"[white]eurokitty doctor --prefix {plan.prefix}[/white]"
    )


def render_doctor(report: dict[str, Any], *, show_banner: bool = True) -> None:
    del show_banner
    console = make_console()
    ok = bool(report["passed"])
    status_lbl = "PASS" if ok else "FAIL"
    status_col = GREEN if ok else BRAND_RED

    tbl = Table(
        title=f"[bold {status_col}]euroKitty doctor [{status_lbl}][/bold {status_col}] [dim]({report['prefix']})[/dim]",
        title_justify="left",
        box=box.ROUNDED,
        border_style=status_col,
        header_style=f"bold {MUTED}",
    )
    tbl.add_column("Check", style="bold white", no_wrap=True)
    tbl.add_column("Status", justify="center", no_wrap=True)
    tbl.add_column("Detail")
    for chk in report["checks"]:
        badge = Text(" OK ", style=f"bold black on {GREEN}") if chk["passed"] else Text(" FAIL ", style=f"bold white on {BRAND_RED}")
        tbl.add_row(chk["name"], badge, chk["detail"])
    console.print(tbl)


def render_connect(endpoint: EndpointInfo, result: dict[str, Any], *, show_banner: bool = True) -> None:
    del show_banner
    console = make_console()
    client = result["client"]
    dry = result["dry_run"]
    label = "DRY RUN" if dry else ("CONNECTED" if client == "omp" else "READY")
    title = f"euroKitty {label}: {'omp' if client == 'omp' else 'Open WebUI'}"

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=f"bold {MUTED}", no_wrap=True)
    grid.add_column(style="white")

    if client == "omp":
        grid.add_row("Endpoint", f"{endpoint.base_url} ({endpoint.model_id})")
        grid.add_row("Config", result["omp_config"])
        for act in result["actions"]:
            grid.add_row("Action", act)
        console.print(Panel(grid, title=title, border_style=BRAND_RED, box=box.ROUNDED))
        console.print("[bold]Next:[/bold] " + "  ·  ".join(result["next_commands"]))
        return

    backend = result.get("openai_api_base_url") or result.get("configured_url", "")
    grid.add_row("Mode", str(result["mode"]))
    grid.add_row("UI URL", str(result["owui_url"]))
    grid.add_row("Backend", str(backend))
    if "command" in result:
        grid.add_row("Docker", str(result["command"]))
    if "launcher_path" in result:
        grid.add_row("Launcher", str(result["launcher_path"]))
    console.print(Panel(grid, title=title, border_style=BRAND_RED, box=box.ROUNDED))


def render_breadchonk_info(info: dict[str, Any], *, show_banner: bool = True) -> None:
    del show_banner
    console = make_console()
    meta = Table.grid(padding=(0, 2))
    meta.add_column(style=f"bold {MUTED}", no_wrap=True)
    meta.add_column(style="white")
    meta.add_row("Adapter", f"{info['adapter_repo_id']} @ {info['adapter_revision'][:12]}")
    meta.add_row("LoRA Spec", f"rank={info['rank']} · alpha={info['alpha']} · use_rslora={info['use_rslora']} (scale {info['scale']})")
    meta.add_row("Targets", f"{info['target_projections']} Shard-1 BF16 projections ({info['affected_parameters']:,} params)")
    meta.add_row("Coverage", info["targets_summary"])
    meta.add_row("Local Bake", info["bake_command"])
    console.print(Panel(meta, title=f"[bold {BRAND_RED}]{info['name']}[/bold {BRAND_RED}]", border_style=BRAND_RED, box=box.ROUNDED))

    rt = Table(title="Runtime Engine Support (--breadchonk)", title_justify="left", box=box.ROUNDED, border_style=BORDER)
    rt.add_column("Engine", style="bold white", no_wrap=True)
    rt.add_column("Quants", style=AMBER)
    rt.add_column("Mode", style="white")
    for row in info["runtime_engines"]:
        rt.add_row(row["engine"], ", ".join(row["quants"]), row["mode"])
    console.print(rt)

    baked = Table(title="Pre-Baked Standalone Checkpoints (-loaf)", title_justify="left", box=box.ROUNDED, border_style=BORDER)
    baked.add_column("Quant", style=f"bold {AMBER}", no_wrap=True)
    baked.add_column("Hugging Face Repo", style="white")
    baked.add_column("Engines", style="cyan")
    for row in info["prebaked_checkpoints"]:
        baked.add_row(row["quant"], row["repo_id"], ", ".join(row["engines"]))
    console.print(baked)


def render_breadchonk_download(res: dict[str, Any], *, show_banner: bool = True) -> None:
    del show_banner
    console = make_console()
    mode = "DRY RUN" if res["dry_run"] else "DOWNLOADED"
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=f"bold {MUTED}", no_wrap=True)
    grid.add_column(style="white")
    grid.add_row("Repo", f"{res['repo_id']} @ {res['revision'][:12]}")
    grid.add_row("Destination", res["dest_dir"])
    grid.add_row("Adapter", res["adapter_path"])
    for act in res["actions"]:
        grid.add_row("Command", act)
    console.print(Panel(grid, title=f"BreadChonk {mode}", border_style=BRAND_RED, box=box.ROUNDED))


def render_breadchonk_bake(res: dict[str, Any], *, show_banner: bool = True) -> None:
    del show_banner
    console = make_console()
    mode = "DRY RUN" if res["dry_run"] else "BAKED"
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=f"bold {MUTED}", no_wrap=True)
    grid.add_column(style="white")
    grid.add_row("Source", f"{res['model_dir']} ({res['source_layout']})")
    grid.add_row("Output", res["out_dir"])
    grid.add_row("Merge Source", res["merge_source"])
    grid.add_row("Projections", f"{res['projections_replaced']} BF16 targets ({res['tensors_stripped']} source keys replaced)")
    grid.add_row("Merged Shard", res["merged_shard"])
    if res.get("merged_shard_sha256"):
        grid.add_row("SHA-256", res["merged_shard_sha256"])
    console.print(Panel(grid, title=f"BreadChonk Bake [{mode}]", border_style=BRAND_RED, box=box.ROUNDED))
