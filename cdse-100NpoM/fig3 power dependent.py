# -*- coding: utf-8 -*-
"""
Created on Thu Jun  5 09:32:20 2025

@author: cj

Fig 3 power dependence original
"""
def analyze_combined_power_dependence(particles, integration_range_820=(600, 680), noise_threshold_820=0.25):
    """
    Analyze and plot power dependence for both 532nm and 820nm excitation in the same figure
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    integration_range_820 : tuple
        (min_wavelength, max_wavelength) for 820nm integration range
    noise_threshold_820 : float
        Threshold for filtering out noisy data for 820nm (in cts mW^-1 s^-1)
    """
    def calculate_area(pl_spectrum, wavelengths, range_limits=None):
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            wavelengths = wavelengths[mask]
            pl_spectrum = pl_spectrum[mask]
        
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            pl_spectrum = pl_spectrum[::-1]
        return abs(np.trapz(pl_spectrum, wavelengths))

    def check_intensity_in_range(spectrum, wavelengths, range_limits):
        """Helper function to check max intensity within specified range"""
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            return np.max(spectrum[mask])
        return np.max(spectrum)

    plt.figure(figsize=(12, 8))

    # Create two different colors for 532nm and 820nm data
    colors = {'532': 'green', '820': 'red'}
    
    # Process both wavelengths
    for wavelength in [532, 820]:
        all_intensities = []
        powers = None
        valid_particles = 0
        total_particles = 0
        
        # Set integration range and threshold based on wavelength
        integration_range = None if wavelength == 532 else integration_range_820
        noise_threshold = 0 if wavelength == 532 else noise_threshold_820
        
        for particle_name, data in particles.items():
            total_particles += 1
            pl_data = data[f'pl_{wavelength}']
            wavelengths = data[f'pl_{wavelength}_wavelengths']
            current_powers = data[f'pl_{wavelength}_powers']
            
            if powers is None:
                powers = current_powers
            
            if pl_data and wavelengths is not None:
                # Check intensity at highest power
                max_power_index = np.argmax(current_powers)
                max_pl_intensity = check_intensity_in_range(pl_data[max_power_index], wavelengths, integration_range)
                if wavelength == 820 and max_pl_intensity <= noise_threshold:
                    print(f"Skipping {particle_name} for {wavelength}nm: Max PL intensity in range ({max_pl_intensity:.3f}) below threshold")
                    continue
                
                integrated_intensities = [calculate_area(spectrum, wavelengths, integration_range) 
                                        for spectrum in pl_data]
                
                valid_particles += 1
                plt.plot(powers, integrated_intensities, 'o-', alpha=0.2, 
                        color=colors[str(wavelength)])
                all_intensities.append(integrated_intensities)
        
        if all_intensities:
            all_intensities = np.array(all_intensities)
            mean_intensities = np.mean(all_intensities, axis=0)
            std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))
            
            integration_range_text = f" ({integration_range[0]}-{integration_range[1]}nm)" if integration_range else ""
            label = f'{wavelength}nm{integration_range_text}\n({valid_particles}/{total_particles} particles)'
            
            plt.errorbar(powers, mean_intensities, yerr=std_error,
                        fmt='o-', color='black', linewidth=2, 
                        label=label, markersize=8, capsize=5)
            
            print(f"\n{wavelength}nm Power Dependence Statistics{integration_range_text}:")
            print(f"Analyzed {valid_particles} out of {total_particles} particles")
            print("Power (µW) | Mean Intensity | Std Error")
            print("-" * 45)
            for p, m, s in zip(powers, mean_intensities, std_error):
                print(f"{p:9.1f} | {m:.2e} | {s:.2e}")
    
    plt.xlabel('Laser Power (µW)')
    plt.ylabel('Integrated PL intensity\n(cts mW$^{-1}$s$^{-1}$)')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Combined Power Dependence Analysis')
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=True, loc='best')
    plt.tight_layout()
    
    return plt.gcf()  # Return the figure object
analyze_combined_power_dependence(particles_data, 
                                integration_range_820=(600, 680), 
                                noise_threshold_820=1.3)
plt.show()
