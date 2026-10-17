"""Build fibre reports from exported TIFFs; publish only when explicitly requested."""

import argparse
from pathlib import Path
import sys

from report_fast import (
    Mlflow,
    Published,
    Report,
    SlideCard,
    XopatEndpoint,
    XopatSession,
    heatmap_layer,
)


def build_report(
    background: str,
    layers: list[tuple[str, str, str]],
    *,
    title: str,
    endpoint: XopatEndpoint,
    opacity: float = 0.55,
    visible: bool = True,
) -> Report:
    """Build ordered (TIFF path, layer name, color) overlays without network calls."""
    shaders = []
    for path, name, color in layers:
        shader = heatmap_layer(path, name=name, color=color, opacity=opacity)
        shader["visible"] = visible
        shaders.append(shader)
    session = XopatSession.from_slide(
        background, shaders, name="Original slide",
        visualization_name=Path(background).stem, endpoint=endpoint,
    )
    return Report(
        title=title,
        blocks=[SlideCard(session, name=Path(background).stem)],
    )


def publish_report(
    report: Report,
    *,
    tracking_uri: str | None,
    experiment_name: str,
    run_name: str,
    description: str,
    user: str | None,
    web_url: str | None = None,
) -> Published:
    """Explicitly publish HTML in a separate run at report/report.html."""
    overrides = {"tracking_uri": tracking_uri}
    if web_url is not None:
        overrides["web_url"] = web_url
    flow = Mlflow.from_env(**overrides)
    published = flow.publish(
        report, artifact_dir="report", filename="report.html",
        experiment_name=experiment_name, run_name=run_name,
        description=description, user=user,
    )
    print(f"Report MLflow run: {published.run_id}\nReport URL: {published.url}", flush=True)
    return published


def reporting_command(
    background: str,
    layers: list[tuple[str, str, str]],
    *,
    title: str,
    endpoint: XopatEndpoint,
    output: str,
) -> list[str]:
    """Return a local-only reporting command with resolved inputs."""
    command = [
        sys.executable, "-u", "-m", "postprocessing.fibres_reporting",
        "--background", background, "--title", title,
        "--opacity", "0.55", "--visible", "true",
        "--xopat-base-url", endpoint.base_url,
        "--xopat-wsi-base-url", endpoint.wsi_base_url,
        "--xopat-image-protocol", endpoint.image_protocol or "",
        "--xopat-mount-root", endpoint.mount_root,
        "--output", output,
    ]
    for path, name, color in layers:
        command.extend(["--layer", path, name, color])
    return command


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", required=True)
    parser.add_argument("--layer", nargs=3, action="append", default=[],
                        metavar=("TIFF", "NAME", "COLOR"))
    parser.add_argument("--title", required=True)
    parser.add_argument("--opacity", type=float, default=0.55)
    parser.add_argument("--visible", choices=("true", "false"), default="true")
    endpoint = XopatEndpoint.from_env()
    parser.add_argument("--xopat-base-url", default=endpoint.base_url)
    parser.add_argument("--xopat-wsi-base-url", default=endpoint.wsi_base_url)
    parser.add_argument("--xopat-image-protocol", default=endpoint.image_protocol)
    parser.add_argument("--xopat-mount-root", default=endpoint.mount_root)
    parser.add_argument("--output", type=Path, default=Path("report.html"))
    args = parser.parse_args(argv)
    endpoint = XopatEndpoint(
        base_url=args.xopat_base_url, wsi_base_url=args.xopat_wsi_base_url,
        image_protocol=args.xopat_image_protocol or None, mount_root=args.xopat_mount_root,
    )
    report = build_report(
        args.background, args.layer, title=args.title, endpoint=endpoint,
        opacity=args.opacity, visible=args.visible == "true",
    )
    print(f"Report saved: {report.write(args.output)}", flush=True)


if __name__ == "__main__":
    main()
