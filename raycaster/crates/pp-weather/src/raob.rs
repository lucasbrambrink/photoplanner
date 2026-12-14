//! NOAA / IGRA / UWYO Upper-Air Radiosonde (RAOB) Sounding Client (`raob.rs`).
//!
//! Direct ground-truth measurement of boundary-layer marine inversions (`inversion_base_asl_m`,
//! `inversion_top_asl_m`, `inversion_strength_k`) and mid/upper tropospheric steering winds
//! (`700/500/300 hPa`) from the US NWS radiosonde network (CONUS + Alaska + Hawaii — Public Domain).
//!
//! Mirrors the audited safety rules from `planner/weather/raob_sounding.py`:
//! - Full CONUS + AK + HI network with coastal/mountain-barrier awareness (never crosses the Sierra
//!   or Cascades to match a coastal site with an inland desert sounding).
//! - Operational 60-minute causality lag (00Z available >= 01:00Z, 12Z available >= 13:00Z).
//! - Shallow surface-skin radiative inversion filter (`agl_base < 35 m && strength_k < 2.2 K`).
//! - Never fabricates missing dewpoints (`Option<f32>` preserved cleanly).

use crate::cache;
use chrono::{DateTime, Duration, TimeZone, Timelike, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub struct RaobStation {
    pub id: &'static str,
    pub spc_id: &'static str,
    pub wmo_id: &'static str,
    pub name: &'static str,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub is_coastal: bool,
}

/// Comprehensive CONUS + Alaska + Hawaii active NWS radiosonde network (closed KCHH removed).
pub const RAOB_STATIONS: &[RaobStation] = &[
    // Pacific Coast & West
    RaobStation { id: "KOAK", spc_id: "OAK", wmo_id: "72493", name: "Oakland, CA", lat: 37.73, lon: -122.22, elev_m: 3.0, is_coastal: true },
    RaobStation { id: "KVBG", spc_id: "VBG", wmo_id: "72393", name: "Vandenberg, CA", lat: 34.75, lon: -120.57, elev_m: 100.0, is_coastal: true },
    RaobStation { id: "KNKX", spc_id: "NKX", wmo_id: "72293", name: "San Diego Miramar, CA", lat: 32.85, lon: -117.12, elev_m: 134.0, is_coastal: true },
    RaobStation { id: "KMFR", spc_id: "MFR", wmo_id: "72597", name: "Medford, OR", lat: 42.37, lon: -122.87, elev_m: 405.0, is_coastal: false },
    RaobStation { id: "KSLE", spc_id: "SLE", wmo_id: "72694", name: "Salem, OR", lat: 44.91, lon: -123.00, elev_m: 61.0, is_coastal: true },
    RaobStation { id: "KUIL", spc_id: "UIL", wmo_id: "72797", name: "Quillayute, WA", lat: 47.95, lon: -124.55, elev_m: 62.0, is_coastal: true },
    RaobStation { id: "KOTX", spc_id: "OTX", wmo_id: "72786", name: "Spokane, WA", lat: 47.68, lon: -117.63, elev_m: 728.0, is_coastal: false },
    // Sierra / Intermountain / Rockies / Southwest
    RaobStation { id: "KREV", spc_id: "REV", wmo_id: "72489", name: "Reno, NV", lat: 39.57, lon: -119.80, elev_m: 1515.0, is_coastal: false },
    RaobStation { id: "KVEF", spc_id: "VEF", wmo_id: "72388", name: "Las Vegas, NV", lat: 36.05, lon: -115.18, elev_m: 697.0, is_coastal: false },
    RaobStation { id: "KLKN", spc_id: "LKN", wmo_id: "72582", name: "Elko, NV", lat: 40.87, lon: -115.73, elev_m: 1608.0, is_coastal: false },
    RaobStation { id: "KBOI", spc_id: "BOI", wmo_id: "72681", name: "Boise, ID", lat: 43.57, lon: -116.22, elev_m: 874.0, is_coastal: false },
    RaobStation { id: "KTFX", spc_id: "TFX", wmo_id: "72776", name: "Great Falls, MT", lat: 47.46, lon: -111.38, elev_m: 1130.0, is_coastal: false },
    RaobStation { id: "KGGW", spc_id: "GGW", wmo_id: "72768", name: "Glasgow, MT", lat: 48.21, lon: -106.62, elev_m: 700.0, is_coastal: false },
    RaobStation { id: "KSLC", spc_id: "SLC", wmo_id: "72572", name: "Salt Lake City, UT", lat: 40.77, lon: -111.97, elev_m: 1289.0, is_coastal: false },
    RaobStation { id: "KRIW", spc_id: "RIW", wmo_id: "72672", name: "Riverton, WY", lat: 43.06, lon: -108.48, elev_m: 1688.0, is_coastal: false },
    RaobStation { id: "KGJT", spc_id: "GJT", wmo_id: "72476", name: "Grand Junction, CO", lat: 39.12, lon: -108.53, elev_m: 1472.0, is_coastal: false },
    RaobStation { id: "KDNR", spc_id: "DNR", wmo_id: "72469", name: "Denver, CO", lat: 39.77, lon: -104.88, elev_m: 1611.0, is_coastal: false },
    RaobStation { id: "KFGZ", spc_id: "FGZ", wmo_id: "72376", name: "Flagstaff, AZ", lat: 35.23, lon: -111.82, elev_m: 2179.0, is_coastal: false },
    RaobStation { id: "KTWC", spc_id: "TWC", wmo_id: "72274", name: "Tucson, AZ", lat: 32.23, lon: -110.95, elev_m: 751.0, is_coastal: false },
    RaobStation { id: "KABQ", spc_id: "ABQ", wmo_id: "72365", name: "Albuquerque, NM", lat: 35.04, lon: -106.62, elev_m: 1619.0, is_coastal: false },
    RaobStation { id: "KEPZ", spc_id: "EPZ", wmo_id: "72364", name: "Santa Teresa, NM", lat: 31.87, lon: -106.70, elev_m: 1252.0, is_coastal: false },
    // Plains / Central / Gulf
    RaobStation { id: "KBIS", spc_id: "BIS", wmo_id: "72764", name: "Bismarck, ND", lat: 46.77, lon: -100.76, elev_m: 506.0, is_coastal: false },
    RaobStation { id: "KABR", spc_id: "ABR", wmo_id: "72659", name: "Aberdeen, SD", lat: 45.45, lon: -98.41, elev_m: 397.0, is_coastal: false },
    RaobStation { id: "KUNR", spc_id: "UNR", wmo_id: "72662", name: "Rapid City, SD", lat: 44.07, lon: -103.21, elev_m: 1030.0, is_coastal: false },
    RaobStation { id: "KLBF", spc_id: "LBF", wmo_id: "72562", name: "North Platte, NE", lat: 41.13, lon: -100.68, elev_m: 847.0, is_coastal: false },
    RaobStation { id: "KOAX", spc_id: "OAX", wmo_id: "72558", name: "Omaha Valley, NE", lat: 41.32, lon: -96.37, elev_m: 350.0, is_coastal: false },
    RaobStation { id: "KMPX", spc_id: "MPX", wmo_id: "72649", name: "Chanhassen, MN", lat: 44.85, lon: -93.56, elev_m: 287.0, is_coastal: false },
    RaobStation { id: "KINL", spc_id: "INL", wmo_id: "72747", name: "International Falls, MN", lat: 48.57, lon: -93.38, elev_m: 361.0, is_coastal: false },
    RaobStation { id: "KGRB", spc_id: "GRB", wmo_id: "72645", name: "Green Bay, WI", lat: 44.49, lon: -88.13, elev_m: 214.0, is_coastal: false },
    RaobStation { id: "KDVN", spc_id: "DVN", wmo_id: "74455", name: "Davenport, IA", lat: 41.61, lon: -90.58, elev_m: 229.0, is_coastal: false },
    RaobStation { id: "KILX", spc_id: "ILX", wmo_id: "74560", name: "Lincoln, IL", lat: 40.15, lon: -89.34, elev_m: 178.0, is_coastal: false },
    RaobStation { id: "KDDC", spc_id: "DDC", wmo_id: "72451", name: "Dodge City, KS", lat: 37.77, lon: -99.97, elev_m: 790.0, is_coastal: false },
    RaobStation { id: "KTOP", spc_id: "TOP", wmo_id: "72456", name: "Topeka, KS", lat: 39.07, lon: -95.63, elev_m: 268.0, is_coastal: false },
    RaobStation { id: "KSGF", spc_id: "SGF", wmo_id: "72440", name: "Springfield, MO", lat: 37.23, lon: -93.40, elev_m: 390.0, is_coastal: false },
    RaobStation { id: "KOUN", spc_id: "OUN", wmo_id: "72357", name: "Norman, OK", lat: 35.18, lon: -97.44, elev_m: 345.0, is_coastal: false },
    RaobStation { id: "KAMA", spc_id: "AMA", wmo_id: "72363", name: "Amarillo, TX", lat: 35.23, lon: -101.70, elev_m: 1099.0, is_coastal: false },
    RaobStation { id: "KMAF", spc_id: "MAF", wmo_id: "72265", name: "Midland, TX", lat: 31.94, lon: -102.19, elev_m: 873.0, is_coastal: false },
    RaobStation { id: "KFWD", spc_id: "FWD", wmo_id: "72249", name: "Fort Worth, TX", lat: 32.83, lon: -97.30, elev_m: 196.0, is_coastal: false },
    RaobStation { id: "KDRT", spc_id: "DRT", wmo_id: "72261", name: "Del Rio, TX", lat: 29.37, lon: -100.92, elev_m: 313.0, is_coastal: false },
    RaobStation { id: "KCRP", spc_id: "CRP", wmo_id: "72251", name: "Corpus Christi, TX", lat: 27.77, lon: -97.50, elev_m: 14.0, is_coastal: true },
    RaobStation { id: "KBRO", spc_id: "BRO", wmo_id: "72250", name: "Brownsville, TX", lat: 25.91, lon: -97.42, elev_m: 7.0, is_coastal: true },
    RaobStation { id: "KLZK", spc_id: "LZK", wmo_id: "72340", name: "Little Rock, AR", lat: 34.84, lon: -92.26, elev_m: 172.0, is_coastal: false },
    RaobStation { id: "KSHV", spc_id: "SHV", wmo_id: "72248", name: "Shreveport, LA", lat: 32.45, lon: -93.84, elev_m: 84.0, is_coastal: false },
    RaobStation { id: "KLCH", spc_id: "LCH", wmo_id: "72240", name: "Lake Charles, LA", lat: 30.12, lon: -93.22, elev_m: 5.0, is_coastal: true },
    RaobStation { id: "KLIX", spc_id: "LIX", wmo_id: "72233", name: "Slidell, LA", lat: 30.34, lon: -89.82, elev_m: 9.0, is_coastal: true },
    // Midwest / Southeast / Appalachia / East Coast
    RaobStation { id: "KDTX", spc_id: "DTX", wmo_id: "72632", name: "Detroit White Lake, MI", lat: 42.70, lon: -83.47, elev_m: 329.0, is_coastal: false },
    RaobStation { id: "KAPX", spc_id: "APX", wmo_id: "72634", name: "Gaylord, MI", lat: 44.91, lon: -84.72, elev_m: 446.0, is_coastal: false },
    RaobStation { id: "KILN", spc_id: "ILN", wmo_id: "72426", name: "Wilmington, OH", lat: 39.42, lon: -83.82, elev_m: 317.0, is_coastal: false },
    RaobStation { id: "KPIT", spc_id: "PIT", wmo_id: "72520", name: "Pittsburgh, PA", lat: 40.53, lon: -80.22, elev_m: 359.0, is_coastal: false },
    RaobStation { id: "KBUF", spc_id: "BUF", wmo_id: "72528", name: "Buffalo, NY", lat: 42.94, lon: -78.73, elev_m: 218.0, is_coastal: false },
    RaobStation { id: "KBNA", spc_id: "BNA", wmo_id: "72327", name: "Nashville, TN", lat: 36.25, lon: -86.56, elev_m: 180.0, is_coastal: false },
    RaobStation { id: "KBMX", spc_id: "BMX", wmo_id: "72230", name: "Birmingham, AL", lat: 33.17, lon: -86.77, elev_m: 178.0, is_coastal: false },
    RaobStation { id: "KFFC", spc_id: "FFC", wmo_id: "72215", name: "Peachtree City, GA", lat: 33.36, lon: -84.57, elev_m: 246.0, is_coastal: false },
    RaobStation { id: "KRNK", spc_id: "RNK", wmo_id: "72318", name: "Blacksburg, VA", lat: 37.20, lon: -80.41, elev_m: 648.0, is_coastal: false },
    RaobStation { id: "KGSO", spc_id: "GSO", wmo_id: "72317", name: "Greensboro, NC", lat: 36.08, lon: -79.95, elev_m: 277.0, is_coastal: false },
    RaobStation { id: "KMHX", spc_id: "MHX", wmo_id: "72305", name: "Morehead City, NC", lat: 34.78, lon: -76.88, elev_m: 11.0, is_coastal: true },
    RaobStation { id: "KCHS", spc_id: "CHS", wmo_id: "72208", name: "Charleston, SC", lat: 32.90, lon: -80.04, elev_m: 15.0, is_coastal: true },
    RaobStation { id: "KJAX", spc_id: "JAX", wmo_id: "72206", name: "Jacksonville, FL", lat: 30.48, lon: -81.70, elev_m: 10.0, is_coastal: true },
    RaobStation { id: "KTBW", spc_id: "TBW", wmo_id: "72210", name: "Tampa Ruskin, FL", lat: 27.70, lon: -82.40, elev_m: 13.0, is_coastal: true },
    RaobStation { id: "KMFL", spc_id: "MFL", wmo_id: "72202", name: "Miami, FL", lat: 25.75, lon: -80.38, elev_m: 4.0, is_coastal: true },
    RaobStation { id: "KEYW", spc_id: "EYW", wmo_id: "72201", name: "Key West, FL", lat: 24.55, lon: -81.79, elev_m: 6.0, is_coastal: true },
    RaobStation { id: "KIAD", spc_id: "IAD", wmo_id: "72403", name: "Sterling, VA", lat: 38.98, lon: -77.49, elev_m: 85.0, is_coastal: false },
    RaobStation { id: "KWAL", spc_id: "WAL", wmo_id: "72402", name: "Wallops Island, VA", lat: 37.93, lon: -75.48, elev_m: 13.0, is_coastal: true },
    RaobStation { id: "KOKX", spc_id: "OKX", wmo_id: "72501", name: "Upton, NY", lat: 40.87, lon: -72.86, elev_m: 20.0, is_coastal: true },
    RaobStation { id: "KALY", spc_id: "ALY", wmo_id: "72518", name: "Albany, NY", lat: 42.69, lon: -73.83, elev_m: 96.0, is_coastal: false },
    RaobStation { id: "KGYX", spc_id: "GYX", wmo_id: "74389", name: "Gray, ME", lat: 43.89, lon: -70.26, elev_m: 125.0, is_coastal: true },
    RaobStation { id: "KCAR", spc_id: "CAR", wmo_id: "72712", name: "Caribou, ME", lat: 46.87, lon: -68.01, elev_m: 191.0, is_coastal: false },
    // Alaska & Hawaii (exact SPC 4-letter/3-letter station codes)
    RaobStation { id: "PANC", spc_id: "PANC", wmo_id: "70273", name: "Anchorage, AK", lat: 61.17, lon: -150.02, elev_m: 40.0, is_coastal: true },
    RaobStation { id: "PAFA", spc_id: "PAFA", wmo_id: "70261", name: "Fairbanks, AK", lat: 64.81, lon: -147.86, elev_m: 135.0, is_coastal: false },
    RaobStation { id: "PANT", spc_id: "PANT", wmo_id: "70398", name: "Annette Island, AK", lat: 55.04, lon: -131.57, elev_m: 37.0, is_coastal: true },
    RaobStation { id: "PAYA", spc_id: "PAYA", wmo_id: "70361", name: "Yakutat, AK", lat: 59.51, lon: -139.67, elev_m: 12.0, is_coastal: true },
    RaobStation { id: "PADQ", spc_id: "PADQ", wmo_id: "70350", name: "Kodiak, AK", lat: 57.75, lon: -152.49, elev_m: 24.0, is_coastal: true },
    RaobStation { id: "PAOM", spc_id: "PAOM", wmo_id: "70200", name: "Nome, AK", lat: 64.51, lon: -165.44, elev_m: 6.0, is_coastal: true },
    RaobStation { id: "PABR", spc_id: "PABR", wmo_id: "70026", name: "Utqiagvik, AK", lat: 71.29, lon: -156.78, elev_m: 12.0, is_coastal: true },
    RaobStation { id: "PHLI", spc_id: "PHLI", wmo_id: "91165", name: "Lihue, HI", lat: 21.98, lon: -159.35, elev_m: 36.0, is_coastal: true },
    RaobStation { id: "PHTO", spc_id: "PHTO", wmo_id: "91285", name: "Hilo, HI", lat: 19.72, lon: -155.07, elev_m: 11.0, is_coastal: true },
    // East & Southern Africa (Safari / Rift Valley / Namib / Cape)
    RaobStation { id: "HKNC", spc_id: "", wmo_id: "63741", name: "Nairobi Dagoretti, Kenya", lat: -1.30, lon: 36.75, elev_m: 1798.0, is_coastal: false },
    RaobStation { id: "HTDA", spc_id: "", wmo_id: "63894", name: "Dar es Salaam, Tanzania", lat: -6.87, lon: 39.20, elev_m: 55.0, is_coastal: true },
    RaobStation { id: "HAAB", spc_id: "", wmo_id: "63450", name: "Addis Ababa Bole, Ethiopia", lat: 8.98, lon: 38.80, elev_m: 2354.0, is_coastal: false },
    RaobStation { id: "FAUP", spc_id: "", wmo_id: "68424", name: "Upington, South Africa", lat: -28.40, lon: 21.26, elev_m: 848.0, is_coastal: false },
    RaobStation { id: "FAOR", spc_id: "", wmo_id: "68263", name: "Irene / Pretoria, South Africa", lat: -25.91, lon: 28.21, elev_m: 1524.0, is_coastal: false },
    RaobStation { id: "FACT", spc_id: "", wmo_id: "68816", name: "Cape Town, South Africa", lat: -33.97, lon: 18.60, elev_m: 46.0, is_coastal: true },
    RaobStation { id: "FYWH", spc_id: "", wmo_id: "68110", name: "Windhoek, Namibia", lat: -22.57, lon: 17.10, elev_m: 1719.0, is_coastal: false },
    RaobStation { id: "FBSK", spc_id: "", wmo_id: "68032", name: "Maun / Okavango, Botswana", lat: -19.98, lon: 23.42, elev_m: 945.0, is_coastal: false },
    // Europe / Alps / Nordics / Iceland / UK
    RaobStation { id: "LIPI", spc_id: "", wmo_id: "16044", name: "Udine Rivolto (Dolomites), Italy", lat: 45.98, lon: 13.05, elev_m: 53.0, is_coastal: false },
    RaobStation { id: "LIML", spc_id: "", wmo_id: "16080", name: "Milan Linate, Italy", lat: 45.43, lon: 9.28, elev_m: 103.0, is_coastal: false },
    RaobStation { id: "EDDM", spc_id: "", wmo_id: "10868", name: "Munich Oberschleissheim, Germany", lat: 48.25, lon: 11.55, elev_m: 489.0, is_coastal: false },
    RaobStation { id: "LOWW", spc_id: "", wmo_id: "11035", name: "Wien Hohe Warte, Austria", lat: 48.25, lon: 16.36, elev_m: 200.0, is_coastal: false },
    RaobStation { id: "LSMP", spc_id: "", wmo_id: "06610", name: "Payerne (Swiss Alps), Switzerland", lat: 46.82, lon: 6.95, elev_m: 491.0, is_coastal: false },
    RaobStation { id: "BIKF", spc_id: "", wmo_id: "04018", name: "Keflavik, Iceland", lat: 63.97, lon: -22.60, elev_m: 54.0, is_coastal: true },
    RaobStation { id: "ENBO", spc_id: "", wmo_id: "01152", name: "Bodo (Lofoten), Norway", lat: 67.27, lon: 14.37, elev_m: 13.0, is_coastal: true },
    RaobStation { id: "ENZV", spc_id: "", wmo_id: "01415", name: "Stavanger Sola, Norway", lat: 58.87, lon: 5.67, elev_m: 14.0, is_coastal: true },
    RaobStation { id: "EGPB", spc_id: "", wmo_id: "03005", name: "Lerwick (Shetland), UK", lat: 60.13, lon: -1.18, elev_m: 84.0, is_coastal: true },
    RaobStation { id: "EGQS", spc_id: "", wmo_id: "03238", name: "Albemarle (North UK), UK", lat: 55.02, lon: -1.88, elev_m: 146.0, is_coastal: false },
    RaobStation { id: "EIDW", spc_id: "", wmo_id: "03953", name: "Valentia, Ireland", lat: 51.93, lon: -10.25, elev_m: 30.0, is_coastal: true },
    RaobStation { id: "LEMD", spc_id: "", wmo_id: "08221", name: "Madrid Barajas, Spain", lat: 40.47, lon: -3.55, elev_m: 633.0, is_coastal: false },
    RaobStation { id: "EFSO", spc_id: "", wmo_id: "02836", name: "Sodankyla (Lapland), Finland", lat: 67.37, lon: 26.63, elev_m: 179.0, is_coastal: false },
    // Patagonia / Andes / South America
    RaobStation { id: "SCCI", spc_id: "", wmo_id: "85934", name: "Punta Arenas (Patagonia), Chile", lat: -53.00, lon: -70.85, elev_m: 37.0, is_coastal: true },
    RaobStation { id: "SAVC", spc_id: "", wmo_id: "87860", name: "Comodoro Rivadavia, Argentina", lat: -45.78, lon: -67.50, elev_m: 46.0, is_coastal: true },
    RaobStation { id: "SAME", spc_id: "", wmo_id: "87418", name: "Mendoza Aero (Andes), Argentina", lat: -32.83, lon: -68.78, elev_m: 704.0, is_coastal: false },
    RaobStation { id: "SCSN", spc_id: "", wmo_id: "85586", name: "Santo Domingo, Chile", lat: -33.65, lon: -71.61, elev_m: 75.0, is_coastal: true },
    RaobStation { id: "SCTE", spc_id: "", wmo_id: "85799", name: "Puerto Montt, Chile", lat: -41.43, lon: -73.09, elev_m: 86.0, is_coastal: true },
    RaobStation { id: "SCFA", spc_id: "", wmo_id: "85442", name: "Antofagasta (Atacama), Chile", lat: -23.43, lon: -70.44, elev_m: 135.0, is_coastal: true },
    // New Zealand / Australia / Japan / Asia-Pacific
    RaobStation { id: "NZNV", spc_id: "", wmo_id: "93844", name: "Invercargill (Fiordland), NZ", lat: -46.42, lon: 168.33, elev_m: 4.0, is_coastal: true },
    RaobStation { id: "NZPP", spc_id: "", wmo_id: "93417", name: "Paraparaumu, NZ", lat: -40.90, lon: 174.98, elev_m: 12.0, is_coastal: true },
    RaobStation { id: "NZWP", spc_id: "", wmo_id: "93112", name: "Whenuapai Auckland, NZ", lat: -36.78, lon: 174.63, elev_m: 27.0, is_coastal: true },
    RaobStation { id: "YMHB", spc_id: "", wmo_id: "94975", name: "Hobart Airport (Tasmania), Australia", lat: -42.83, lon: 147.50, elev_m: 27.0, is_coastal: true },
    RaobStation { id: "YMML", spc_id: "", wmo_id: "94866", name: "Melbourne Airport, Australia", lat: -37.67, lon: 144.83, elev_m: 132.0, is_coastal: true },
    RaobStation { id: "YBAS", spc_id: "", wmo_id: "94326", name: "Alice Springs (Red Centre), Australia", lat: -23.80, lon: 133.89, elev_m: 547.0, is_coastal: false },
    RaobStation { id: "RJCO", spc_id: "", wmo_id: "47412", name: "Sapporo (Hokkaido), Japan", lat: 43.06, lon: 141.33, elev_m: 26.0, is_coastal: true },
    RaobStation { id: "RJTT", spc_id: "", wmo_id: "47646", name: "Tateno (Mt Fuji / Kanto), Japan", lat: 36.06, lon: 140.13, elev_m: 31.0, is_coastal: false },
    RaobStation { id: "RJFF", spc_id: "", wmo_id: "47807", name: "Fukuoka (Kyushu), Japan", lat: 33.58, lon: 130.38, elev_m: 15.0, is_coastal: true },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaobLevel {
    pub pressure_hpa: f32,
    pub alt_asl_m: f32,
    pub temp_c: f32,
    pub dewpoint_c: Option<f32>,
    pub wind_east_ms: Option<f32>,
    pub wind_north_ms: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaobSounding {
    pub station_id: String,
    pub station_name: String,
    pub distance_km: f32,
    pub station_elev_m: f32,
    pub valid_utc: String,
    pub age_hours: f32,
    /// Measured marine / subsidence inversion base ASL (`m`) — where coastal stratus actually tops out.
    pub inversion_base_asl_m: Option<f32>,
    /// Measured marine / subsidence inversion top ASL (`m`).
    pub inversion_top_asl_m: Option<f32>,
    /// Measured inversion temperature rise (`K`).
    pub inversion_strength_k: f32,
    /// `true` when the detected inversion shows a moist boundary layer (`T - Td <= 3.5 °C`) capped
    /// by significantly drier free-tropospheric air aloft (true cloud-sea marine/valley lid, not dry subsidence).
    #[serde(default)]
    pub is_moist_capping_inversion: bool,
    /// Measured 850 / 700 / 500 / 300 hPa steering wind vectors `(u_east_ms, v_north_ms)`.
    #[serde(default)]
    pub steering_wind_850_ms: Option<(f32, f32)>,
    pub steering_wind_700_ms: Option<(f32, f32)>,
    pub steering_wind_500_ms: Option<(f32, f32)>,
    #[serde(default)]
    pub steering_wind_300_ms: Option<(f32, f32)>,
    pub levels: Vec<RaobLevel>,
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6371.0;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat * 0.5).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon * 0.5).sin().powi(2);
    2.0 * r * a.clamp(0.0, 1.0).sqrt().asin()
}

/// Selects the best synoptic RAOB station within `max_km`, avoiding cross-barrier coastal/inland mismatches
/// (e.g., never assigning Reno `KREV` to Big Sur or Oakland `KOAK` to high inland Nevada).
pub fn select_best_raob_station(
    lat: f64,
    lon: f64,
    is_coastal_query: bool,
    max_km: f64,
) -> Option<(RaobStation, f64)> {
    let mut best: Option<(RaobStation, f64, f64)> = None;
    for &st in RAOB_STATIONS {
        let dist = haversine_km(lat, lon, st.lat, st.lon);
        if dist > max_km {
            continue;
        }
        // Penalize crossing a major coastal/mountain divide (e.g. Pacific coast vs Great Basin)
        let barrier_penalty = if is_coastal_query && !st.is_coastal {
            240.0
        } else if !is_coastal_query && st.is_coastal && lon > -120.5 && lon < -100.0 {
            220.0
        } else {
            0.0
        };
        let score = dist + barrier_penalty;
        if best.map(|(_, _, b)| score < b).unwrap_or(true) {
            best = Some((st, dist, score));
        }
    }
    best.and_then(|(st, dist, score)| {
        // Reject if only cross-barrier stations exist beyond 300 km effective distance
        if score <= max_km + 120.0 {
            Some((st, dist))
        } else {
            None
        }
    })
}

/// Returns the latest operationally available synoptic RAOB cycle (`00Z` or `12Z`) with a 60-minute
/// causality lag (`00Z` ready at `01:00Z`, `12Z` ready at `13:00Z`).
pub fn latest_available_raob_cycle(reference_utc: DateTime<Utc>) -> DateTime<Utc> {
    let ready = reference_utc - Duration::minutes(60);
    let cyc_h = if ready.hour() >= 12 { 12 } else { 0 };
    Utc.with_ymd_and_hms(
        ready.year(),
        ready.month(),
        ready.day(),
        cyc_h,
        0,
        0,
    )
    .single()
    .unwrap_or(ready)
}

use chrono::Datelike;

/// Extracts the strongest real boundary-layer/subsidence thermal inversion (`<= 4200 m ASL`),
/// filtering out shallow nighttime surface radiative skin inversions (`agl_base < 35 m && dT < 2.2 K`),
/// and checks whether the inversion exhibits a moist capping signature (cloud-sea lid).
pub fn detect_inversion_from_levels_detailed(
    levels: &[RaobLevel],
    station_elev_m: f32,
) -> (Option<f32>, Option<f32>, f32, bool) {
    if levels.len() < 3 {
        return (None, None, 0.0, false);
    }
    let mut best_base: Option<f32> = None;
    let mut best_top: Option<f32> = None;
    let mut best_dt = 0.0_f32;
    let mut best_moist_cap = false;

    let mut i = 0usize;
    while i + 1 < levels.len() {
        let z0 = levels[i].alt_asl_m;
        if z0 > 4200.0 {
            break;
        }
        if levels[i + 1].temp_c > levels[i].temp_c {
            let base_idx = i;
            let base_z = z0;
            let base_t = levels[i].temp_c;
            let mut j = i + 1;
            let mut max_t = levels[j].temp_c;
            let mut top_z = levels[j].alt_asl_m;
            let mut top_idx = j;
            while j + 1 < levels.len()
                && levels[j + 1].alt_asl_m <= 4500.0
                && levels[j + 1].temp_c >= levels[j].temp_c - 0.15
            {
                j += 1;
                if levels[j].temp_c > max_t {
                    max_t = levels[j].temp_c;
                    top_z = levels[j].alt_asl_m;
                    top_idx = j;
                }
            }
            let dt = max_t - base_t;
            let agl_base = (base_z - station_elev_m).max(0.0);
            let is_shallow_skin = agl_base < 35.0 && dt < 2.2;
            if !is_shallow_skin && dt >= 0.8 {
                // Check for moist capping signature: high humidity (T - Td <= 3.5 C) at/just below
                // inversion base AND drying jump across/above the lid (T - Td increases by >= 3 C or >= 5 C aloft)
                let min_dd_below = levels[base_idx.saturating_sub(2)..=base_idx]
                    .iter()
                    .filter_map(|l| l.dewpoint_c.map(|td| (l.temp_c - td).max(0.0)))
                    .fold(f32::INFINITY, f32::min);
                let max_dd_above = levels[top_idx..=(top_idx + 2).min(levels.len() - 1)]
                    .iter()
                    .filter_map(|l| l.dewpoint_c.map(|td| (l.temp_c - td).max(0.0)))
                    .fold(0.0_f32, f32::max);
                let is_moist_cap = min_dd_below <= 3.5
                    && (max_dd_above >= min_dd_below + 3.0 || max_dd_above >= 5.0);
                // Prefer moist-capped inversions slightly over dry aloft subsidence inversions
                let eff_score = dt + if is_moist_cap { 1.5 } else { 0.0 };
                let best_score = best_dt + if best_moist_cap { 1.5 } else { 0.0 };
                if eff_score > best_score {
                    best_dt = dt;
                    best_base = Some(base_z);
                    best_top = Some(top_z);
                    best_moist_cap = is_moist_cap;
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    (best_base, best_top, best_dt, best_moist_cap)
}

/// Backward-compatible wrapper returning `(inversion_base_asl_m, inversion_top_asl_m, strength_k)`.
pub fn detect_inversion_from_levels(
    levels: &[RaobLevel],
    station_elev_m: f32,
) -> (Option<f32>, Option<f32>, f32) {
    let (b, t, dt, _) = detect_inversion_from_levels_detailed(levels, station_elev_m);
    (b, t, dt)
}

fn find_wind_near(levels: &[RaobLevel], target_hpa: f32) -> Option<(f32, f32)> {
    levels
        .iter()
        .filter_map(|l| {
            let (u, vw) = (l.wind_east_ms?, l.wind_north_ms?);
            let dp = (l.pressure_hpa - target_hpa).abs();
            if dp <= 35.0 {
                Some((dp, (u, vw)))
            } else {
                None
            }
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, uv)| uv)
}

/// Parses IEM/NOAA RAOB JSON (`profiles[0].profile`) cleanly without fabricating missing dewpoints
/// or aborting the entire sounding when an individual wind-only level has a `null` temperature!
pub fn parse_raob_json(
    v: &serde_json::Value,
    st: RaobStation,
    dist_km: f64,
    valid_utc: DateTime<Utc>,
    ref_utc: DateTime<Utc>,
) -> Option<RaobSounding> {
    let profiles = v.get("profiles")?.as_array()?;
    let first = profiles.first()?;
    let rows = first.get("profile")?.as_array()?;
    let mut levels = Vec::with_capacity(rows.len());
    for row in rows {
        let (Some(p_f), Some(z_f), Some(t_f)) = (
            row.get("pres").and_then(|x| x.as_f64()),
            row.get("hght").and_then(|x| x.as_f64()),
            row.get("tmpc").and_then(|x| x.as_f64()),
        ) else {
            continue;
        };
        let (p, z, t) = (p_f as f32, z_f as f32, t_f as f32);
        if !p.is_finite() || !z.is_finite() || !t.is_finite() || p <= 0.0 || t < -120.0 || t > 70.0 {
            continue;
        }
        let td = row
            .get("dwpc")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .filter(|d| d.is_finite() && *d > -120.0 && *d <= t + 0.5);
        let (u, v_w) = match (
            row.get("sknt").and_then(|x| x.as_f64()),
            row.get("drct").and_then(|x| x.as_f64()),
        ) {
            (Some(kts), Some(dir_deg)) if kts.is_finite() && dir_deg.is_finite() && kts >= 0.0 => {
                let spd = kts * 0.514444;
                let rad = dir_deg.to_radians();
                // Meteorological wind direction is "from": eastward = -spd * sin(dir), northward = -spd * cos(dir)
                (Some((-spd * rad.sin()) as f32), Some((-spd * rad.cos()) as f32))
            }
            _ => (None, None),
        };
        levels.push(RaobLevel {
            pressure_hpa: p,
            alt_asl_m: z,
            temp_c: t,
            dewpoint_c: td,
            wind_east_ms: u,
            wind_north_ms: v_w,
        });
    }
    if levels.len() < 4 {
        return None;
    }
    levels.sort_by(|a, b| a.alt_asl_m.total_cmp(&b.alt_asl_m));

    let (inv_base, inv_top, inv_dt, is_moist_cap) =
        detect_inversion_from_levels_detailed(&levels, st.elev_m);

    let age_h = ((ref_utc - valid_utc).num_minutes().max(0) as f32) / 60.0;
    Some(RaobSounding {
        station_id: st.id.to_string(),
        station_name: st.name.to_string(),
        distance_km: dist_km as f32,
        station_elev_m: st.elev_m,
        valid_utc: valid_utc.to_rfc3339(),
        age_hours: age_h,
        inversion_base_asl_m: inv_base,
        inversion_top_asl_m: inv_top,
        inversion_strength_k: inv_dt,
        is_moist_capping_inversion: is_moist_cap,
        steering_wind_850_ms: find_wind_near(&levels, 850.0),
        steering_wind_700_ms: find_wind_near(&levels, 700.0),
        steering_wind_500_ms: find_wind_near(&levels, 500.0),
        steering_wind_300_ms: find_wind_near(&levels, 300.0),
        levels,
    })
}

/// Fetches the latest operationally available RAOB sounding for `(lat, lon)` (cached 3 hours).
/// Uses NOAA SPC observed upper-air text (US Public Domain) first so commercial mode & non-commercial
/// mode share the same authoritative NOAA feed, with IEM JSON fallback in non-commercial mode.
pub fn fetch_nearest_raob(
    lat: f64,
    lon: f64,
    is_coastal_query: bool,
    reference_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<RaobSounding> {
    let (st, dist_km) = select_best_raob_station(lat, lon, is_coastal_query, 380.0)?;
    // Clamp reference_utc to Utc::now() so future-date forecasts still look up the latest real sounding
    // (or callers should pass Utc::now() directly).
    let obs_ref_utc = reference_utc.min(Utc::now());
    let cycle_utc = latest_available_raob_cycle(obs_ref_utc);
    let ts_key = cycle_utc.format("%Y%m%d%H").to_string();
    let cache_key = format!("raob_v2_{}_{}", st.id, ts_key);

    if let Some(cached) = cache::get_json::<RaobSounding>(cache_dir, &cache_key, 10_800) {
        return Some(cached);
    }

    let ts_iso = cycle_utc.format("%Y-%m-%dT%H:%M:%SZ").to_string();
    let mut urls: Vec<(String, &'static str)> = Vec::new();
    if !st.spc_id.is_empty() {
        urls.push((
            format!(
                "https://www.spc.noaa.gov/exper/soundings/{}_OBS/{}.txt",
                cycle_utc.format("%y%m%d%H"),
                st.spc_id
            ),
            "spc",
        ));
        // Also try 3-letter suffix for AK/HI if 4-letter fails on SPC
        if st.spc_id.len() == 4 {
            urls.push((
                format!(
                    "https://www.spc.noaa.gov/exper/soundings/{}_OBS/{}.txt",
                    cycle_utc.format("%y%m%d%H"),
                    &st.spc_id[1..]
                ),
                "spc",
            ));
        }
    }
    // International WMO stations (or non-commercial fallback): query IEM & University of Wyoming
    if st.spc_id.is_empty() || !cache::is_commercial_mode() {
        if !st.wmo_id.is_empty() {
            let ddhh = cycle_utc.format("%d%H");
            urls.push((
                format!(
                    "https://weather.uwyo.edu/cgi-bin/sounding?TYPE=TEXT%3ALIST&YEAR={}&MONTH={}&FROM={}&TO={}&STNM={}",
                    cycle_utc.format("%Y"),
                    cycle_utc.format("%m"),
                    ddhh,
                    ddhh,
                    st.wmo_id
                ),
                "uwyo",
            ));
        }
        urls.push((
            format!(
                "https://mesonet.agron.iastate.edu/json/raob.py?station={}&ts={}",
                st.id, ts_iso
            ),
            "iem",
        ));
    }

    let agent = cache::http_client();
    for (url, kind) in urls {
        let Ok(resp) = agent.get(&url).call() else {
            continue;
        };
        let Ok(bytes) = cache::read_bounded(resp.into_reader(), 1024 * 1024) else {
            continue;
        };
        match kind {
            "spc" => {
                if let Ok(text) = std::str::from_utf8(&bytes) {
                    if let Some(sounding) =
                        parse_spc_raob_txt(text, st, dist_km, cycle_utc, obs_ref_utc)
                    {
                        cache::put_json(cache_dir, &cache_key, &sounding);
                        return Some(sounding);
                    }
                }
            }
            "uwyo" => {
                if let Ok(text) = std::str::from_utf8(&bytes) {
                    if let Some(sounding) =
                        parse_uwyo_raob_txt(text, st, dist_km, cycle_utc, obs_ref_utc)
                    {
                        cache::put_json(cache_dir, &cache_key, &sounding);
                        return Some(sounding);
                    }
                }
            }
            _ => {
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    if let Some(sounding) =
                        parse_raob_json(&v, st, dist_km, cycle_utc, obs_ref_utc)
                    {
                        cache::put_json(cache_dir, &cache_key, &sounding);
                        return Some(sounding);
                    }
                }
            }
        }
    }
    None
}

/// Parses University of Wyoming `TEXT:LIST` global WMO upper-air soundings
/// (`PRES HGHT TEMP DWPT RELH MIXR DRCT SKNT ...`).
pub fn parse_uwyo_raob_txt(
    text: &str,
    st: RaobStation,
    dist_km: f64,
    valid_utc: DateTime<Utc>,
    ref_utc: DateTime<Utc>,
) -> Option<RaobSounding> {
    let mut levels = Vec::new();
    let mut in_table = false;
    for line in text.lines() {
        let t = line.trim();
        if t.contains("PRES") && t.contains("HGHT") && t.contains("TEMP") {
            in_table = true;
            continue;
        }
        if !in_table {
            continue;
        }
        if t.starts_with("</PRE>") || t.starts_with("Station information") {
            break;
        }
        if t.is_empty() || t.starts_with("---") || t.starts_with("hPa") {
            continue;
        }
        let cols: Vec<&str> = t.split_whitespace().collect();
        if cols.len() < 4 {
            continue;
        }
        let (Ok(p), Ok(z), Ok(tc)) = (
            cols[0].parse::<f32>(),
            cols[1].parse::<f32>(),
            cols[2].parse::<f32>(),
        ) else {
            continue;
        };
        if !p.is_finite()
            || !z.is_finite()
            || !tc.is_finite()
            || p <= 0.0
            || p > 1100.0
            || z < -500.0
            || tc < -120.0
            || tc > 70.0
        {
            continue;
        }
        let td: Option<f32> = cols
            .get(3)
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|&d| d.is_finite() && d > -120.0 && d <= tc + 0.5);
        let dir: Option<f64> = cols
            .get(6)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&d| (0.0..=360.0).contains(&d));
        let kts: Option<f64> = cols
            .get(7)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&k| (0.0..=300.0).contains(&k));
        let (u, vw) = match (kts, dir) {
            (Some(k), Some(d)) => {
                let spd = k * 0.514444;
                let rad = d.to_radians();
                (Some((-spd * rad.sin()) as f32), Some((-spd * rad.cos()) as f32))
            }
            _ => (None, None),
        };
        levels.push(RaobLevel {
            pressure_hpa: p,
            alt_asl_m: z,
            temp_c: tc,
            dewpoint_c: td,
            wind_east_ms: u,
            wind_north_ms: vw,
        });
    }
    if levels.len() < 4 {
        return None;
    }
    levels.sort_by(|a, b| a.alt_asl_m.total_cmp(&b.alt_asl_m));
    let (inv_base, inv_top, inv_dt, is_moist_cap) =
        detect_inversion_from_levels_detailed(&levels, st.elev_m);
    let age_h = ((ref_utc - valid_utc).num_minutes().max(0) as f32) / 60.0;
    Some(RaobSounding {
        station_id: st.id.to_string(),
        station_name: st.name.to_string(),
        distance_km: dist_km as f32,
        station_elev_m: st.elev_m,
        valid_utc: valid_utc.to_rfc3339(),
        age_hours: age_h,
        inversion_base_asl_m: inv_base,
        inversion_top_asl_m: inv_top,
        inversion_strength_k: inv_dt,
        is_moist_capping_inversion: is_moist_cap,
        steering_wind_850_ms: find_wind_near(&levels, 850.0),
        steering_wind_700_ms: find_wind_near(&levels, 700.0),
        steering_wind_500_ms: find_wind_near(&levels, 500.0),
        steering_wind_300_ms: find_wind_near(&levels, 300.0),
        levels,
    })
}

/// Parses NOAA SPC public-domain `%RAW%` upper-air sounding text (`PRES, HGHT, TEMP, DWPT, WDIR, WSPD`),
/// skipping individual malformed/missing rows rather than aborting the entire sounding.
pub fn parse_spc_raob_txt(
    text: &str,
    st: RaobStation,
    dist_km: f64,
    valid_utc: DateTime<Utc>,
    ref_utc: DateTime<Utc>,
) -> Option<RaobSounding> {
    let mut in_raw = false;
    let mut levels = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("%RAW%") {
            in_raw = true;
            continue;
        }
        if t.starts_with("%END%") {
            break;
        }
        if !in_raw || t.is_empty() {
            continue;
        }
        let cols: Vec<&str> = t.split(',').map(|s| s.trim()).collect();
        if cols.len() < 6 {
            continue;
        }
        let (Ok(p), Ok(z), Ok(tc)) = (
            cols[0].parse::<f32>(),
            cols[1].parse::<f32>(),
            cols[2].parse::<f32>(),
        ) else {
            continue;
        };
        if !p.is_finite()
            || !z.is_finite()
            || !tc.is_finite()
            || p <= 0.0
            || z < -500.0
            || tc < -120.0
            || tc > 70.0
        {
            continue;
        }
        let td: Option<f32> = cols[3]
            .parse::<f32>()
            .ok()
            .filter(|&d| d.is_finite() && d > -120.0 && d <= tc + 0.5);
        let dir: Option<f64> = cols[4].parse::<f64>().ok().filter(|&d| (0.0..=360.0).contains(&d));
        let kts: Option<f64> = cols[5].parse::<f64>().ok().filter(|&k| (0.0..=300.0).contains(&k));
        let (u, vw) = match (kts, dir) {
            (Some(k), Some(d)) => {
                let spd = k * 0.514444;
                let rad = d.to_radians();
                (Some((-spd * rad.sin()) as f32), Some((-spd * rad.cos()) as f32))
            }
            _ => (None, None),
        };
        levels.push(RaobLevel {
            pressure_hpa: p,
            alt_asl_m: z,
            temp_c: tc,
            dewpoint_c: td,
            wind_east_ms: u,
            wind_north_ms: vw,
        });
    }
    if levels.len() < 4 {
        return None;
    }
    levels.sort_by(|a, b| a.alt_asl_m.total_cmp(&b.alt_asl_m));
    let (inv_base, inv_top, inv_dt, is_moist_cap) =
        detect_inversion_from_levels_detailed(&levels, st.elev_m);
    let age_h = ((ref_utc - valid_utc).num_minutes().max(0) as f32) / 60.0;
    Some(RaobSounding {
        station_id: st.id.to_string(),
        station_name: st.name.to_string(),
        distance_km: dist_km as f32,
        station_elev_m: st.elev_m,
        valid_utc: valid_utc.to_rfc3339(),
        age_hours: age_h,
        inversion_base_asl_m: inv_base,
        inversion_top_asl_m: inv_top,
        inversion_strength_k: inv_dt,
        is_moist_capping_inversion: is_moist_cap,
        steering_wind_850_ms: find_wind_near(&levels, 850.0),
        steering_wind_700_ms: find_wind_near(&levels, 700.0),
        steering_wind_500_ms: find_wind_near(&levels, 500.0),
        steering_wind_300_ms: find_wind_near(&levels, 300.0),
        levels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_raob_skin_inversion_filtered_and_real_marine_inversion_detected() {
        let levels = vec![
            // Shallow surface skin inversion (agl=0..25m, dT=+1.4K) -> must be ignored!
            RaobLevel { pressure_hpa: 1015.0, alt_asl_m: 10.0, temp_c: 11.0, dewpoint_c: Some(10.5), wind_east_ms: None, wind_north_ms: None },
            RaobLevel { pressure_hpa: 1012.0, alt_asl_m: 35.0, temp_c: 12.4, dewpoint_c: Some(10.8), wind_east_ms: None, wind_north_ms: None },
            RaobLevel { pressure_hpa: 970.0, alt_asl_m: 420.0, temp_c: 10.5, dewpoint_c: Some(10.2), wind_east_ms: None, wind_north_ms: None },
            // Real marine subsidence inversion (420m -> 760m, dT=+6.5K)!
            RaobLevel { pressure_hpa: 930.0, alt_asl_m: 760.0, temp_c: 17.0, dewpoint_c: Some(2.0), wind_east_ms: None, wind_north_ms: None },
            RaobLevel { pressure_hpa: 850.0, alt_asl_m: 1500.0, temp_c: 12.0, dewpoint_c: None, wind_east_ms: None, wind_north_ms: None },
        ];
        let (base, top, dt) = detect_inversion_from_levels(&levels, 10.0);
        assert_eq!(base, Some(420.0));
        assert_eq!(top, Some(760.0));
        assert!((dt - 6.5).abs() < 1e-4);
    }

    #[test]
    fn test_raob_causality_lag_and_spc_parse() {
        let t = Utc.with_ymd_and_hms(2026, 6, 15, 12, 30, 0).unwrap();
        let cyc = latest_available_raob_cycle(t);
        // At 12:30Z, 12Z sounding is not yet operationally available (needs 13:00Z) -> must return 00Z
        assert_eq!(cyc.hour(), 0);

        let spc = "\
%TITLE%
 OAK 260615/0000
%RAW%
 1012.0,   10.0,  14.0,  12.0, 270.0,  10.0
  960.0,  480.0,  11.5,  11.0, 280.0,  14.0
  920.0,  850.0,  18.5, -9999.0, 290.0, 18.0
  700.0, 3120.0,   4.0,  -8.0, 270.0,  25.0
%END%
";
        let st = RAOB_STATIONS[0];
        let parsed = parse_spc_raob_txt(spc, st, 15.0, cyc, t).expect("SPC RAOB parse");
        assert!(parsed.levels[2].dewpoint_c.is_none(), "missing -9999 dewpoint must stay None");
        assert_eq!(parsed.inversion_base_asl_m, Some(480.0));
        assert!(parsed.steering_wind_700_ms.is_some());
    }

    #[test]
    fn test_global_raob_station_selection_and_uwyo_parse() {
        // Masai Mara -> Nairobi Dagoretti (HKNC, WMO 63741)
        let (mara_st, mara_dist) =
            select_best_raob_station(-1.4931, 35.1439, false, 450.0).expect("Nairobi RAOB");
        assert_eq!(mara_st.wmo_id, "63741");
        assert!(mara_st.spc_id.is_empty());
        assert!(mara_dist < 220.0);

        // Seceda / Dolomites -> Udine Rivolto (LIPI, WMO 16044)
        let (dolo_st, _) =
            select_best_raob_station(46.6003, 11.7244, false, 450.0).expect("Udine RAOB");
        assert_eq!(dolo_st.wmo_id, "16044");

        // Torres del Paine -> Punta Arenas (SCCI, WMO 85934)
        let (tdp_st, _) =
            select_best_raob_station(-50.9423, -73.4068, false, 450.0).expect("Punta Arenas RAOB");
        assert_eq!(tdp_st.wmo_id, "85934");

        // Kirkjufell Iceland -> Keflavik (BIKF, WMO 04018)
        let (ice_st, _) =
            select_best_raob_station(64.9245, -23.3122, true, 450.0).expect("Keflavik RAOB");
        assert_eq!(ice_st.wmo_id, "04018");

        // UWyo TEXT:LIST parse test
        let uwyo = "\
<PRE>
-----------------------------------------------------------------------------
   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT   THTA   THTE   THTV
    hPa     m      C      C      %    g/kg    deg   knot     K      K      K
-----------------------------------------------------------------------------
  824.0   1798   18.4   12.4     68   10.9     95      8  308.4  341.0  310.4
  750.0   2580   13.0    9.5     79    9.9    105     12  311.2  341.4  313.1
  700.0   3155    9.8    1.8     57    6.2    110     16  314.0  333.2  315.1
  500.0   5860   -5.7  -18.7     35    1.8    260     24  326.5  332.6  326.9
</PRE>
";
        let t = Utc.with_ymd_and_hms(2026, 6, 15, 14, 0, 0).unwrap();
        let cyc = latest_available_raob_cycle(t);
        let parsed = parse_uwyo_raob_txt(uwyo, mara_st, mara_dist, cyc, t).expect("UWyo parse");
        assert_eq!(parsed.levels.len(), 4);
        assert!(parsed.steering_wind_700_ms.is_some());
        assert!(parsed.steering_wind_500_ms.is_some());
    }
}
