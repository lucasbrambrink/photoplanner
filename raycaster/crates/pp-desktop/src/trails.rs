//! Curated Outdoor Photography Trails & Classic Vantage Viewpoints draped directly in 3D on the DEM.

#[derive(Debug, Clone)]
pub struct PhotoTrail {
    pub name: &'static str,
    pub distance_mi: f32,
    pub gain_ft: u32,
    pub best_light: &'static str,
    pub vantage_lat: f64,
    pub vantage_lon: f64,
    /// Geographic polyline `[[lon, lat], ...]` draped onto the 3D terrain mesh
    pub coords: Vec<[f64; 2]>,
}

pub fn trails_for_landmark(slug: &str) -> Vec<PhotoTrail> {
    match slug {
        "half-dome" | "el-capitan" => vec![
            PhotoTrail {
                name: "Glacier Point & Sentinel Dome",
                distance_mi: 2.2,
                gain_ft: 450,
                best_light: "Sunset Alpenglow",
                vantage_lat: 37.7279,
                vantage_lon: -119.5735,
                coords: vec![
                    [-119.5844, 37.7124],
                    [-119.5838, 37.7180],
                    [-119.5840, 37.7232],
                    [-119.5790, 37.7260],
                    [-119.5735, 37.7279],
                ],
            },
            PhotoTrail {
                name: "Panorama Trail (Illilouette Ridge)",
                distance_mi: 8.5,
                gain_ft: 1400,
                best_light: "Late Afternoon Side-Light",
                vantage_lat: 37.7215,
                vantage_lon: -119.5565,
                coords: vec![
                    [-119.5735, 37.7279],
                    [-119.5660, 37.7230],
                    [-119.5595, 37.7190],
                    [-119.5565, 37.7215],
                    [-119.5490, 37.7265],
                    [-119.5435, 37.7285],
                ],
            },
            PhotoTrail {
                name: "Mist Trail -> Sub Dome Approach",
                distance_mi: 14.2,
                gain_ft: 4800,
                best_light: "Sunrise & First Light",
                vantage_lat: 37.7345,
                vantage_lon: -119.5320,
                coords: vec![
                    [-119.5580, 37.7320],
                    [-119.5495, 37.7295],
                    [-119.5415, 37.7285],
                    [-119.5345, 37.7325],
                    [-119.5285, 37.7385],
                    [-119.5315, 37.7438],
                    [-119.5332, 37.7459],
                ],
            },
            PhotoTrail {
                name: "Taft Point & Fissures Overlook",
                distance_mi: 2.3,
                gain_ft: 350,
                best_light: "Sunset Rim-Light",
                vantage_lat: 37.7131,
                vantage_lon: -119.6042,
                coords: vec![
                    [-119.5865, 37.7115],
                    [-119.5930, 37.7122],
                    [-119.5990, 37.7135],
                    [-119.6042, 37.7131],
                ],
            },
        ],
        "mt-tam" => vec![
            PhotoTrail {
                name: "East Peak Plankwalk & Fire Lookout",
                distance_mi: 1.4,
                gain_ft: 320,
                best_light: "Marine Fog Sunset",
                vantage_lat: 37.9289,
                vantage_lon: -122.5778,
                coords: vec![
                    [-122.5865, 37.9235],
                    [-122.5825, 37.9265],
                    [-122.5778, 37.9289],
                ],
            },
            PhotoTrail {
                name: "Trojan Point -> Ridgecrest Crest",
                distance_mi: 3.6,
                gain_ft: 680,
                best_light: "Pacific Sunset Above Fog Sea",
                vantage_lat: 37.9165,
                vantage_lon: -122.6150,
                coords: vec![
                    [-122.5965, 37.9235],
                    [-122.6050, 37.9205],
                    [-122.6150, 37.9165],
                    [-122.6265, 37.9110],
                ],
            },
        ],
        "grand-teton" => vec![
            PhotoTrail {
                name: "Delta Lake & Amphitheater Trail",
                distance_mi: 7.4,
                gain_ft: 2300,
                best_light: "Sunrise Alpenglow",
                vantage_lat: 43.7325,
                vantage_lon: -110.7720,
                coords: vec![
                    [-110.7395, 43.7330],
                    [-110.7510, 43.7305],
                    [-110.7625, 43.7315],
                    [-110.7720, 43.7325],
                ],
            },
            PhotoTrail {
                name: "Cascade Canyon Overlook",
                distance_mi: 4.8,
                gain_ft: 1100,
                best_light: "Morning Granite Relief",
                vantage_lat: 43.7660,
                vantage_lon: -110.7680,
                coords: vec![
                    [-110.7350, 43.7580],
                    [-110.7495, 43.7625],
                    [-110.7610, 43.7650],
                    [-110.7680, 43.7660],
                ],
            },
        ],
        "mt-rainier" => vec![
            PhotoTrail {
                name: "Skyline Loop (Panorama Point)",
                distance_mi: 5.5,
                gain_ft: 1700,
                best_light: "Alpenglow Sunset",
                vantage_lat: 46.8045,
                vantage_lon: -121.7325,
                coords: vec![
                    [-121.7365, 46.7865],
                    [-121.7345, 46.7945],
                    [-121.7325, 46.8045],
                    [-121.7240, 46.7985],
                ],
            },
        ],
        "moab" => vec![
            PhotoTrail {
                name: "Delicate Arch Slickrock Rim",
                distance_mi: 3.0,
                gain_ft: 480,
                best_light: "Sunset Sandstone Glow",
                vantage_lat: 38.7422,
                vantage_lon: -109.5008,
                coords: vec![
                    [-109.5205, 38.7358],
                    [-109.5120, 38.7392],
                    [-109.5055, 38.7418],
                    [-109.5008, 38.7422],
                ],
            },
        ],
        _ => Vec::new(),
    }
}
