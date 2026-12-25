"""The render looks by name and their options on the command line, the same for the viewer and to_mp4 (renderer.RenderOptions has the fields).

"academic", the default: a white page with a light floor and soft shadows, for figures. "studio": the dark backdrop. "realistic": physically based
light in a place (places.py), with skin and clothes if wanted (person.py). Each is a choice of its own; none changes the others."""
from __future__ import annotations

from diffneusim.viz.places import PLACES

LOOKS = ("academic", "studio", "realistic")
SKINS = ("off", "human", "half", "glass")     # nothing | a dressed person | one side dressed, the other side muscles and bones | see-through over muscles and bones


def look_name(look: str) -> str:
    """A look by its present name: the academic one was called "paper" first."""
    return "academic" if look == "paper" else look


def add_arguments(ap) -> None:
    g = ap.add_argument_group("look", "academic is the default; the other options here belong to --look realistic")
    g.add_argument("--look", choices=LOOKS, type=look_name, default="academic", help="academic (white backdrop, light floor), studio (dark backdrop) or realistic (physically based light in a place)")
    g.add_argument("--place", default=None, help=f"surroundings and ground: {', '.join(PLACES)}, or a 360-degree photo of your own (.hdr, .exr); default studio")
    g.add_argument("--place-yaw", type=float, default=None, help="turn the place, and with it the light, about the vertical [rad]; default: along the first view")
    g.add_argument("--place-at", type=float, nargs="+", default=None, metavar=("X Y", "AZIMUTH"), help="where the middle of the court, the pitch or the track's straight lies in the world [m], and the azimuth of its length [rad]; default: about the clip")
    g.add_argument("--skin", choices=SKINS, default=None, help="skin and clothes over a full-body model: human (a dressed person), half (the side toward the camera stays open), glass (a clear shell)")
    g.add_argument("--clothes", default=None, help="the dressed person's shirt and shorts from this file, solved for the record beforehand (tools/clothes)")
    g.add_argument("--skin-picture", default=None, help="a picture of your own for the dressed person's skin, laid out for MakeHuman's base mesh (tools/humanskin/skin_picture.py makes one); default: a computed skin")
    g.add_argument("--no-glasses", action="store_true", help="the dressed person without sunglasses")
    g.add_argument("--wipe", type=float, nargs="+", default=None, metavar=("SHARE", "TO"), help="open the bodies left of a thin line at this share of the picture's width; two numbers: clip times [s] between which the line runs across the picture")
    g.add_argument("--wipe-skin", choices=[k for k in SKINS if k != "half"], default=None, help="what is left of that line: off (bones and muscles, the default) or glass")
    g.add_argument("--subframes", type=int, default=None, help="renders averaged into each picture: smoother, slower; default 16 for films and stills, up to 64 where something moves fast")
    g.add_argument("--shutter", type=float, default=None, help="exposure time [s], for motion blur; 0 freezes the motion")
    g.add_argument("--aperture", type=float, default=None, help="lens radius [m], for depth of field; 0 keeps all sharp")


def options(args) -> dict:
    """The parsed arguments as fields of RenderOptions; what was not given keeps its default there."""
    given = {k: getattr(args, k) for k in ("place", "place_yaw", "place_at", "skin", "clothes", "skin_picture", "wipe", "wipe_skin", "subframes", "shutter", "aperture") if getattr(args, k) is not None}
    if "wipe" in given:
        assert len(given["wipe"]) <= 2, f"--wipe: a share, or two times: {given['wipe']}"
        given["wipe"] = given["wipe"][0] if len(given["wipe"]) == 1 else tuple(given["wipe"])
    if args.no_glasses:
        given["glasses"] = False
    assert args.clothes is None or args.skin in ("human", "half") or args.wipe_skin == "human", "--clothes: a dressed person wears them: --skin human or half"
    assert args.skin_picture is None or args.skin in ("human", "half") or args.wipe_skin == "human", "--skin-picture: the skin of a dressed person: --skin human or half"
    assert args.look == "realistic" or not given, f"--{', --'.join(k.replace('_', '-') if k != 'glasses' else 'no-glasses' for k in given)}: these need --look realistic"
    return dict(look=args.look, **given)
