from types import SimpleNamespace as NS

from spektrafilm.profiles.io import PROFILES

DIGESTED = []


def init_params(film_profile="kodak_portra_400", print_profile="kodak_portra_endura"):
    if film_profile not in PROFILES or print_profile not in PROFILES:
        raise FileNotFoundError(film_profile + "/" + print_profile)
    return NS(film=NS(name=film_profile, is_positive=film_profile == "fujifilm_velvia_100"), print=NS(name=print_profile),
              io=NS(input_color_space="ProPhoto RGB", input_cctf_decoding=False, output_color_space="sRGB",
                    output_cctf_encoding=True, scan_film=False),
              camera=NS(auto_exposure=True, auto_exposure_method="center_weighted", exposure_compensation_ev=0.0,
                        film_format_mm=35.0),
              film_render=NS(dir_couplers=NS(amount=1.0), grain=NS(active=True, particle_area_um2=0.2),
                             halation=NS(active=True, halation_amount=1.0)),
              enlarger=NS(print_exposure=1.0, y_filter_shift=0.0, m_filter_shift=0.0, preflash_exposure=0.0),
              scanner=NS(unsharp_mask=(0.7, 0.7)), settings=NS(preview_mode=False, preview_max_size=640))


def digest_params(p, apply_stocks_specifics=True):
    DIGESTED.append(p)
    return p
