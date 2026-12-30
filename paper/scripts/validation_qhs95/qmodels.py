import math
def isochrone(*, total_mass, b):
    M=total_mass
    def density(r):
        return (1/4)*M*b*(b + 2*math.sqrt(b**2 + r**2))/(math.pi*(b + math.sqrt(b**2 + r**2))**2*(b**2 + r**2)**(3/2))
    density.prime=lambda r: -3/4*M*b*r*(b + 2*math.sqrt(b**2 + r**2))/(math.pi*(b + math.sqrt(b**2 + r**2))**2*(b**2 + r**2)**(5/2)) + (1/2)*M*b*r/(math.pi*(b + math.sqrt(b**2 + r**2))**2*(b**2 + r**2)**2) - 1/2*M*b*r*(b + 2*math.sqrt(b**2 + r**2))/(math.pi*(b + math.sqrt(b**2 + r**2))**3*(b**2 + r**2)**2)
    density.second=lambda r: M*b*(-3*r**2/(b**2 + r**2)**3 + 3*r**2*(b + 2*math.sqrt(b**2 + r**2))/((b + math.sqrt(b**2 + r**2))*(b**2 + r**2)**3) - 2*r**2/((b + math.sqrt(b**2 + r**2))*(b**2 + r**2)**(5/2)) + (3/4)*(b + 2*math.sqrt(b**2 + r**2))*(5*r**2/(b**2 + r**2) - 1)/(b**2 + r**2)**(5/2) - 1/2*(r**2/(b**2 + r**2) - 1)/(b**2 + r**2)**2 + (1/2)*(b + 2*math.sqrt(b**2 + r**2))*(r**2/(b**2 + r**2)**(3/2) + 3*r**2/((b + math.sqrt(b**2 + r**2))*(b**2 + r**2)) - 1/math.sqrt(b**2 + r**2))/((b + math.sqrt(b**2 + r**2))*(b**2 + r**2)**(3/2)))/(math.pi*(b + math.sqrt(b**2 + r**2))**2)
    return density

import math
class IsochronePotential:
    radial_center_allowed = True
    def __init__(self, *, total_mass, b, G=1.0):
        self.gm=G*total_mass; self.b=b; self.central_potential=-self.gm/(2*b)
    def __call__(self, r):
        b=self.b; GM=self.gm; return -GM/(b+math.sqrt(b*b+r*r))
    def offset_from_center(self, r):
        b=self.b; GM=self.gm; a=math.sqrt(b*b+r*r); return GM*r*r/(2*b*(a+b)**2)
    def prime(self, r):
        b=self.b; GM=self.gm; return GM*r/((b + math.sqrt(b**2 + r**2))**2*math.sqrt(b**2 + r**2))
    def second(self, r):
        b=self.b; GM=self.gm; return -GM*(r**2*(b + math.sqrt(b**2 + r**2))*(b**2 + r**2)**(3/2) + 2*r**2*(b**2 + r**2)**2 - (b + math.sqrt(b**2 + r**2))*(b**2 + r**2)**(5/2))/((b + math.sqrt(b**2 + r**2))**3*(b**2 + r**2)**3)

def patch_profile_jobs():
    import dm_spikes.profile_jobs as pj
    def _direct_initial_state(config, density):
        parameters = config["density"].get("parameters", {})
        if config["density"]["factory"] == "qmodels:isochrone":
            initial_potential = IsochronePotential(**parameters, G=config.get("G", 1.0))
        else:
            raise RuntimeError("patched only for isochrone")
        eddington_options = dict(config.get("eddington", {}))
        eddington_options["central_potential"] = initial_potential.central_potential
        phi_initial, direct_df = pj._initial_state(
            density, config["boundary"], config.get("r_ref"), config.get("G", 1.0),
            initial_potential=initial_potential, eddington_kwargs=eddington_options,
        )
        return phi_initial, direct_df, initial_potential.central_potential
    pj._direct_initial_state = _direct_initial_state
