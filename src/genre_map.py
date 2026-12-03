GENRE_FAMILY = {}
_FAMILIES = {
    "pop": ["pop", "pop-film", "power-pop", "indie-pop", "synth-pop", "k-pop", "j-pop",
            "cantopop", "mandopop", "j-idol", "j-dance", "happy", "party", "romance"],
    "rock_alt": ["rock", "alt-rock", "alternative", "indie", "grunge", "psych-rock",
                 "rock-n-roll", "rockabilly", "hard-rock", "punk", "punk-rock", "emo",
                 "goth", "j-rock", "british", "guitar", "garage", "ska"],
    "metal_hard": ["metal", "heavy-metal", "black-metal", "death-metal", "grindcore",
                   "metalcore", "hardcore", "industrial"],
    "hiphop_rnb": ["hip-hop", "r-n-b", "soul", "funk", "trip-hop", "groove"],
    "electronic_dance": ["edm", "electro", "electronic", "house", "deep-house",
                         "chicago-house", "progressive-house", "techno", "minimal-techno",
                         "detroit-techno", "trance", "dubstep", "drum-and-bass",
                         "breakbeat", "club", "dance", "hardstyle", "idm", "dub", "disco",
                         "work-out"],
    "latin": ["latin", "latino", "reggaeton", "salsa", "samba", "pagode", "sertanejo",
              "forro", "mpb", "brazil", "tango", "spanish"],
    "world_regional": ["afrobeat", "indian", "iranian", "turkish", "malay", "french",
                       "german", "swedish", "world-music", "reggae", "dancehall"],
    "country_folk": ["country", "bluegrass", "honky-tonk", "folk", "singer-songwriter",
                     "songwriter", "acoustic"],
    "jazz_blues_classical": ["jazz", "blues", "classical", "opera", "piano", "gospel"],
    "chill_ambient": ["ambient", "chill", "sleep", "study", "new-age", "sad"],
    "kids_media": ["kids", "children", "disney", "anime", "comedy", "show-tunes"],
}
for fam, genres in _FAMILIES.items():
    for g in genres:
        GENRE_FAMILY[g] = fam
