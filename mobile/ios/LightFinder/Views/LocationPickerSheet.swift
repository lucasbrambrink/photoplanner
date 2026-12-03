import SwiftUI

struct LocationPickerSheet: View {
    @ObservedObject var viewModel: LightFinderViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                // Current GPS location shortcut
                Section {
                    Button {
                        viewModel.requestCurrentGPSLocation()
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: "location.fill")
                                .foregroundStyle(.orange)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Use My GPS Location")
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(.white)
                                Text("Stream 3D terrain & HRRR corridor at your exact coordinates")
                                    .font(.caption)
                                    .foregroundStyle(.white.opacity(0.65))
                            }
                        }
                    }
                }

                // Live geocode search results
                if viewModel.isSearchingPlaces {
                    Section("Search Results") {
                        HStack(spacing: 10) {
                            ProgressView().tint(.orange)
                            Text("Searching places…")
                                .foregroundStyle(.white.opacity(0.7))
                        }
                    }
                } else if !viewModel.placeSearchResults.isEmpty {
                    Section("Search Results") {
                        ForEach(viewModel.placeSearchResults) { place in
                            Button {
                                viewModel.selectPlace(place)
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(place.name)
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(.white)
                                    Text("\(place.subtitle) · \(Int((place.elev_m * 3.28084).rounded())) ft")
                                        .font(.caption)
                                        .foregroundStyle(.white.opacity(0.65))
                                }
                            }
                        }
                    }
                }

                // Flagship LightFinder presets
                Section("Flagship Landmarks") {
                    ForEach(viewModel.snapshot?.presets ?? []) { preset in
                        let selected = viewModel.snapshot?.location_slug == preset.slug
                        Button {
                            viewModel.selectPreset(preset.slug)
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(preset.name)
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(.white)
                                    Text("\(preset.region) · \(Int((preset.elev_m * 3.28084).rounded())) ft")
                                        .font(.caption)
                                        .foregroundStyle(.white.opacity(0.65))
                                }
                                Spacer()
                                if selected {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundStyle(.orange)
                                }
                            }
                        }
                    }
                }
            }
            .searchable(
                text: $viewModel.placeSearchQuery,
                placement: .navigationBarDrawer(displayMode: .always),
                prompt: "Search any peak, park, or city…"
            )
            .onSubmit(of: .search) {
                viewModel.performPlaceSearch()
            }
            .onChange(of: viewModel.placeSearchQuery) { _ in
                if viewModel.placeSearchQuery.count >= 3 {
                    viewModel.performPlaceSearch()
                }
            }
            .navigationTitle("Explore Light")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Close") { dismiss() }
                        .foregroundStyle(.orange)
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}
