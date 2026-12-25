# EmissionSimModules/emission_distribution_class.py

class EmissionParams:
    def __init__(self, leak_sizes=None, well_counts=None, comp_counts=None):
        self.leak_sizes = leak_sizes or {}
        self.well_counts = well_counts or {}
        self.comp_counts = comp_counts or {}
