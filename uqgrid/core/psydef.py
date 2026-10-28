import numpy as np
import logging
from itertools import count
from uqgrid.utils.tools import csr_add_row, csr_set_row
import networkx as nx
import json

logger = logging.getLogger(__name__)

# Import base classes from the new file
from uqgrid.core.base_models import (
    DeviceModel,
    DynamicGenerator,
    Exciter,
    Governor,
    Motor,
    Stabilizer,
)

# IMPORT DEVICE IMPLEMENTATIONS
from uqgrid.models.load_imp import cinj_load, jac_load

class Bus(object):
    """ Generic bus class.

        Attributes:
            n (int): bus number
            type (int): bus type (Bus.PQ=1, Bus.PV=2, Bus.SLACK=3)
    """

    # Bus type constants
    PQ = 1
    PV = 2
    SLACK = 3

    _ids = count(0)

    def __init__(self, id_tag, bus_type):
        self.id = id_tag  # This id is for external reference
        self.i = next(
            self._ids
        )  # This id is sequentially created, for internal numbering
        self.type = bus_type  # Bus.PQ, Bus.PV, or Bus.SLACK

        # these can be set at a later time
        self.baseKV = -1
        self.dummy = False

        # registers
        self.loads = []

    def set_vinit(self, v0m, v0a):
        self.v0m = v0m
        self.v0a = v0a

    def set_alpha(self, alpha):
        # This is a stupid way to deal with the alpha issue.
        # (TODO): remove this typecode and refactor with something that makes sense.
        self.alpha = alpha


class Branch(object):
    """ Generic branch class """

    def __init__(self, i, j, r, x, sh=0.0, tap=0.0, shift=0.0, rateA=0.0, rateB=0.0, rateC=0.0):
        self.fr = i
        self.to = j
        self.r = r  # resistance (p.u)
        self.x = x  # reactance (p.u)
        self.sh = sh  # shunt reactance (p.u)
        self.tap = tap
        self.shift = shift
        self.rateA = rateA  # line rating A (MVA)
        self.rateB = rateB  # line rating B (MVA)
        self.rateC = rateC  # line rating C (MVA)


class Load(DeviceModel):
    """ Class for load model. """
    # (NOTE) This class is a bit inconsistent wit the rest. The load is created
    # at the static level (power flow) but, by default (as in PSSE), it is a ZIP
    # load model that plays a role in the dynamics.
    # I have decided to make this load a "DeviceModel" that will share interface
    # with the rest of the models and also participate in the "theta" vector of
    # parameters. Perhaps in the future, I will turn Load to be a vanilla object
    # and automatically generate a ZIPLoad device (similar to what we do when we 
    # add dynamics to a generator)

    def __init__(self, bus, tag, pload, qload, basemva):
        DeviceModel.__init__(self, 0, 0, 7, tag, 'ZIPLoad')
        self.bus = bus
        self.pload = pload/basemva
        self.qload = qload/basemva

        # By default this will be a pure impedance load
        self.alpha = 1.0

        # Load weight (if multiple loads, weight < 1.0)
        self.weight = 1.0

        # By default this load is type static
        self.dynamic = 0

        # We initialize v0 to -1 to indicate there has not been a power-flow
        self.v0 = -1.0

        # theta = [pload, qload, alpha, weight]
        self.initialized = False

    def set_alpha(self, alpha):
        assert alpha <= 1.0
        assert alpha >= 0.0
        self.alpha = alpha

    def initialize(self, vm, va, p, q, x, y, psys):
        # set base voltage
        self.v0 = vm
        self.initialized = True
        pass

    def initialize_theta(self, theta):
        idx = self.par_ptr

        theta[idx] = self.pload
        theta[idx + 1] = self.qload
        theta[idx + 2] = self.alpha
        theta[idx + 3] = self.weight
        theta[idx + 4] = self.v0
        
        yload = (self.pload + 1j*self.qload)/(self.v0**2.0)
        
        theta[idx + 5] = yload.real
        theta[idx + 6] = yload.imag

    def preallocate_jacobian(self, idxs, psys, power_injection):
        return []

    def preallocate_hessian(self, h_nnz, idxs, psys):
        pass

    def residual_diff(self, F, z, v, theta, idxs, power_injection):
        pass

    def residual_pinj(self, F, z, v, theta, idxs):

        vm = v[2*self.bus]

        pl = self.pload
        ql = self.qload
        v0 = self.v0
        alpha = self.alpha

        F[2*self.bus] += -alpha*pl*(vm/v0)**2.0 - (1 - alpha)*pl
        F[2*self.bus + 1] += alpha*ql*(vm/v0)**2.0 + (1 - alpha)*ql

    def residual_cinj(self, F, z, v, theta, idx):
        cinj_load(F, z, v, theta, idx)

    def residual_jac(self, J, z, v, theta, idxs, power_injection):
        jac_load(z, v, theta, idxs, J.data, J.indptr, J.indices, power_injection)

    def residual_hess(self, H, z, v, theta, idxs):
        # (TODO) Need to refactor and fit residual_hes into residual_hess. But I remember
        # i needed to call the hessian of the load before the rest of the objects to avoid
        # an issue? Make sure it is correct
        pass

    def residual_hes(self, H, z, v, theta, dev):

        HP = H[dev + 2*self.bus]
        HQ = H[dev + 2*self.bus + 1]

        Pl = self.pload
        Ql = self.qload
        v0 = self.v0
        vm = v[2*self.bus]
        alpha = self.alpha

        col = np.zeros(2)
        val = np.zeros(2)

        row = dev + 2*self.bus
        col[0] = dev + 2*self.bus
        val[0] = -alpha*2.0*Pl*(1.0/v0)**2.0
        csr_add_row(HP.data, HP.indptr, HP.indices, 1, row, col, val)

        # second row
        row = dev + 2*self.bus
        col[0] = dev + 2*self.bus
        val[0] = alpha*(2.0*Ql*(1.0/v0)**2.0)
        csr_add_row(HQ.data, HQ.indptr, HQ.indices, 1, row, col, val)

    def gradient_alpha(self, G, z, v, theta, dev, power_injection):

        if power_injection:
            vm = v[2*self.bus]
            va = v[2*self.bus + 1]
        else:
            vr = v[2*self.bus]
            vi = v[2*self.bus + 1]
            vm = np.sqrt(vr**2.0 + vi**2.0)
            va = np.arctan2(vi, vr)

        Pl = self.pload
        Ql = self.qload
        v0 = self.v0
        alpha = self.alpha

        if power_injection:
            G[2*self.bus] += -Pl*(vm/v0)**2.0 + Pl
            G[2*self.bus + 1] += Ql*(vm/v0)**2.0 - Ql
        else:
            dylda = (Pl + 1j*Ql)/(v0**2.0)
            vm2 = vr*vr + vi*vi
            vm2_tld = 0.2

            G[2*self.bus] -= vr*dylda.real - vi*dylda.imag
            G[2*self.bus + 1] -= vr*dylda.imag + vi*dylda.real

            if vm2 > vm2_tld:
                G[2*self.bus] += (Pl*vr - Ql*vi)/vm2
                G[2*self.bus + 1] += (Ql*vr + Pl*vi)/vm2
            else:
                G[2*self.bus] += (Pl*vr - Ql*vi)/vm2_tld
                G[2*self.bus + 1] += (Ql*vr + Pl*vi)/vm2_tld

    def gradient_pp_alpha(self, GX, z, v, theta, dev):

        vm = v[2*self.bus]

        Pl = self.pload
        Ql = self.qload
        v0 = self.v0
        alpha = self.alpha

        vm_idx = dev + 2*self.bus

        GX[vm_idx, vm_idx] = -2.0*Pl*(vm/v0)**2.0/vm
        GX[vm_idx + 1, vm_idx] = 2.0*Ql*(vm/v0)**2.0/vm

class Generator(object):
    def __init__(self, bus, idx_name, psch, qsch, pgub, pglb, qgub, qglb, basemva, internal_id, mbase, vset=None):
        self.bus = bus
        self.idx = idx_name
        self.psch = psch/basemva
        self.qsch = qsch/basemva
        self.pgub = pgub/basemva
        self.pglb = pglb/basemva
        self.qgub = qgub/basemva
        self.qglb = qglb/basemva
        self.has_dynamic_model = False
        self.internal_id = internal_id
        self.vset = vset

        if mbase > 0:
            self.mbase = mbase
        else:
            self.mbase = -1

    def set_dynamic_true(self):
        self.has_dynamic_model = True

    def set_dynamic_false(self):
        self.has_dynamic_model = False

class Shunt(object):
    def __init__(self, bus, gsh, bsh, basemva, *, is_switched=False):
        self.bus = bus
        self.gsh = gsh/basemva
        self.bsh = bsh/basemva
        self.is_switched = bool(is_switched)

class BusFault(object):
    def __init__(self, bus, rfault):

        self.bus = bus
        self.rfault = rfault
        self.active = False

    def apply(self):
        self.active = True

    def remove(self):
        self.active = False

    def residual_pinj(self, F, v):
        vm = v[2*self.bus]
        F[2*self.bus] -= vm*vm*(1.0/self.rfault)

    def residual_cinj(self, F, v):
        vr = v[2*self.bus]
        vi = v[2*self.bus + 1]
        yfault = 1/self.rfault
        
        F[2*self.bus] -= yfault*vr
        F[2*self.bus + 1] -= yfault*vi

    def residual_jac(self, J, z, v, theta, dev, power_injection):

        vm = v[2*self.bus]
        col = np.zeros(2)
        val = np.zeros(2)
        yfault = 1/self.rfault

        if power_injection:
            # first row
            row = dev + 2*self.bus
            col[0] = dev + 2*self.bus
            val[0] = -2*(1.0/self.rfault)*vm
            csr_add_row(J.data, J.indptr, J.indices, 1, row, col, val)
        else:
            row = dev + 2*self.bus
            col[0] = dev + 2*self.bus
            val[0] = -yfault
            csr_add_row(J.data, J.indptr, J.indices, 1, row, col, val)
            
            row = dev + 2*self.bus + 1
            col[0] = dev + 2*self.bus + 1
            val[0] = -yfault
            csr_add_row(J.data, J.indptr, J.indices, 1, row, col, val)

    def residual_hes(self, HESS, z, v, theta, dev):

        col = np.zeros(2)
        val = np.zeros(2)

        H2 = HESS[dev + 2*self.bus]
        row = dev + 2*self.bus
        col[0] = dev + 2*self.bus
        val[0] = -2*(1.0/self.rfault)
        csr_add_row(H2.data, H2.indptr, H2.indices, 1, row, col, val)

class COI(DeviceModel):
    """
        Simple COI model. Rather than computing it a posteriori, we include it as a state variable.
        This is useful to account for it in transient stability indexes. 

        NOTE: the indexes and parameters of the generators are retrieved in the initialization.
        This means that if a new generator is added after adding the COI model, it will not be
        accounted for. 
    """
    def __init__(self):
        DeviceModel.__init__(self, 0, 1, 0, "COI1", 'COI')

    def initialize(self, vm, va, p, q, x, y, psys):
        self.w_idx = np.array(psys.genspeed_idx_set())
        self.H = np.array([gen.H for gen in psys.gendyn])

    def initialize_theta(self, theta):
        pass

    def preallocate_jacobian(self, idxs, psys, power_injection):
        coord = []
        ap = idxs[1]
        w_idxs = self.w_idx
        row = ap
        cols = w_idxs
        coord.append([row, cols])
        return coord
    
    def residual_diff(self, F, z, v, theta, idxs, power_injection):
        ap = idxs[1]
        wsum = np.dot(self.H, z[self.w_idx])
        hsum = np.sum(self.H)
        F[ap] = z[ap] - (wsum/hsum)
        return None

    def residual_pinj(self, F, z, v, theta, idxs, alpha=False):
        pass
    
    def residual_jac(self, J, z, v, theta, idxs, power_injection):
        
        ap = idxs[1]
        ngens = self.H.shape[0]
        hsum = np.sum(self.H)

        row = ap
        col = np.zeros(ngens + 1)
        val = np.zeros(ngens + 1)
        col[:ngens] = self.w_idx
        col[ngens] = ap
        val[:ngens] = -(1.0/hsum)*self.H
        val[ngens] = 1.0
        
        csr_add_row(J.data, J.indptr, J.indices, ngens + 1, row, col, val)

# System class
class Psystem:
    def __init__(self, basemva=100.0):

        self.basemva = basemva

        self.nbuses = 0
        self.nbranches = 0
        self.nloads = 0
        self.ngens = 0
        self.nshunts = 0
        self.nevents = 0

        self.events = []
        self.buses = []
        self.branches = []
        self.loads = []
        self.shunts = []
        self.gens = []
        self.COI = []

        self.fault_events = []

        # OSL signal injectors (forced oscillations, colored noise).
        # See uqgrid/osl/. Empty by default → zero-overhead in integrators.
        self.signal_injectors = []
        self.dynamic_model_redirects = []

        # Dynamic devices
        self.gendyn = []
        self.static_gens = []
        self.exc = []
        self.gov = []
        self.pss = []
        self.mot = []

        # Devices are those elements external
        # to the admittance matrix
        self.devices = []
        self.num_devices = 0
        self.num_dof_alg = 0
        self.num_dof_dif = 0
        self.num_pars = 0

        # power flow variables
        self.nslack = 0
        self.npv = 0
        self.npq = 0

        # flags
        self.assembled = -1
        self.init_flag = False
        self.geo_flag = False
        self.power_injection = False

        # numerical integration flags.
        # perhaps this should not be here?
        self.first_jacobian_evaluation = True

    def __str__(self):
        return (
            "Power system instance composed of:\n" +
            "\tNumber of buses %d. Number of branches %d\n" %
            (self.nbuses, self.nbranches) + "\tNumber of generators: %d.\n" %
            (len(self.gens)) + "\tNumber of exciters: %d.\n" %
            (len(self.exc)) + "\tNumber of governors: %d.\n" %
            (len(self.gov)) + "\tNumerical information: \n" +
            "\t\tSize of dynamic state vector: %d\n" %
            (self.num_dof_dif) + "\t\tSize of algebraic state vector: %d\n" %
            (self.num_dof_alg))

    def add_device(self, device):
        """ This function must be called after adding each device. Should 
            be general to every dynamic device. It will update the global
            degrees of freedom and assign a pointer to the device in the
            global vector.
        """

        # register numba function reference
        #self.rhs_funcs.append(device.residual_diff_numba)

        self.devices.append(device)
        self.devices[-1].set_pointers(self.num_dof_dif, self.num_dof_alg,
                                      self.num_pars, self.num_devices)
        dif, alg, pars = self.devices[-1].getdim()
        self.num_devices += 1
        self.num_dof_alg += alg
        self.num_dof_dif += dif
        self.num_pars += pars

    def add_bus(self, n, bus_type):
        self.buses.append(Bus(n, bus_type))
        self.nbuses += 1

        if bus_type == Bus.SLACK:
            self.nslack += 1
        elif bus_type == Bus.PV:
            self.npv += 1
        elif bus_type == Bus.PQ:
            self.npq += 1
        else:
            raise ValueError(f"Incorrect bus type found: {bus_type}")

    def add_load(self, bus, tag, pload, qload):
        self.loads.append(Load(bus, tag, pload, qload, self.basemva))
        self.add_device(self.loads[-1])
        self.nloads += 1

    def add_shunt(self, bus, gsh, bsh, *, is_switched=False):
        self.shunts.append(Shunt(bus, gsh, bsh, self.basemva, is_switched=is_switched))
        self.nshunts += 1

    def add_branch(self, i, j, r, x, sh=0.0, tap=0.0, shift=0.0, rateA=0.0, rateB=0.0, rateC=0.0):
        self.branches.append(Branch(i, j, r, x, sh=sh, tap=tap, shift=shift, rateA=rateA, rateB=rateB, rateC=rateC))
        self.nbranches += 1

    def add_gen(self, bus, idx_name, psch, qsch, pgub=0.0, pglb=0.0, qgub=0.0, qglb=0.0, mbase=-1, vset=None):
        self.gens.append(Generator(bus, idx_name, psch, qsch, pgub, pglb, qgub, qglb, self.basemva, self.ngens, mbase=mbase, vset=vset))
        self.ngens += 1

    def add_busfault(self, bus, rfault):
        self.fault_events.append(BusFault(bus, rfault))

    def add_signal_injector(self, injector):
        self.signal_injectors.append(injector)

    def add_gen_dynamics(self, gen, gendynamics):
        assert isinstance(gen, Generator)
        assert isinstance(gendynamics, DynamicGenerator)
        self.gendyn.append(gendynamics)
        self.add_device(self.gendyn[-1])
        gendynamics.set_bus(gen.bus)
        if gen.mbase > 0:
            ratio = gen.mbase/self.basemva
            gendynamics.set_ratio(ratio)
        # pair gen dynamics with static generator
        gendynamics.set_static_gen_idx(gen.internal_id)

    def add_static_gen(self, static_gen):
        self.static_gens.append(static_gen)
        self.add_device(static_gen)

    def add_load_dynamics(self, load, loaddynamics):
        assert isinstance(load, Load)
        assert isinstance(loaddynamics, Motor)
        self.mot.append(loaddynamics)
        self.add_device(self.mot[-1])
        load.dynamic = 1
        loaddynamics.set_weight(load.weight)
        loaddynamics.set_bus(load.bus)

    def set_load_weights(self, bus, new_weight):
        """ Re-sets load weights at specified node. """

        # implemented for case where we have two loads only.
        assert len(self.buses[bus].loads) == 2
        assert self.init_flag == False

        ptot = self.buses[bus].loads[0].pload + self.buses[bus].loads[1].pload
        qtot = self.buses[bus].loads[0].qload + self.buses[bus].loads[1].qload

        self.buses[bus].loads[0].weight = new_weight
        self.buses[bus].loads[0].pload = ptot*new_weight
        self.buses[bus].loads[0].qload = qtot*new_weight

        self.buses[bus].loads[1].weight = 1 - new_weight
        self.buses[bus].loads[1].pload = ptot*(1 - new_weight)
        self.buses[bus].loads[1].qload = qtot*(1 - new_weight)

        # do this BEFORE loading dynamic file
        assert self.buses[bus].loads[0].dynamic == 0
        assert self.buses[bus].loads[1].dynamic == 0

    def assemble(self):
        """ creates essential data structures """
        graph = [[] for i in range(self.nbuses)]

        for branch in self.branches:
            graph[branch.fr].append(branch.to)
            graph[branch.to].append(branch.fr)

        # create networkx graph
        edgelist = [(branch.fr, branch.to) for branch in self.branches]
        G = nx.Graph()
        G.add_edges_from(edgelist)
        self.graph = G

        # lazy way to get unique elements (due to parallel lines).
        # Might be OK because in general, connectivity in psys is sparse.
        for i in range(len(graph)):
            graph[i] = list(set(graph[i]))

        self.graph_list = graph
        """ These additional data structures are a memory waste
            but should work much faster and I can work with them
            in Numba.
        """

        # find node with the maximum connections
        max_con = max(map(len, graph))
        self.max_con = max_con

        graph_mat = -1*np.ones((self.nbuses, 1 + max_con), dtype=np.int64)
        for i in range(len(graph)):
            graph_mat[i, 0] = len(graph[i])
            for j in range(graph_mat[i, 0]):
                graph_mat[i, 1 + j] = graph[i][j]
        self.graph_mat = graph_mat
        """ register loads and generators connected to buses """
        for load in self.loads:
            bus = load.bus
            self.buses[bus].loads.append(load)
        """ for each bus with multiple loads, calculate weights """
        for bus in self.buses:
            if len(bus.loads) <= 1:
                pass
            tot_load = 0.0
            for load in bus.loads:
                tot_load += load.pload
            for load in bus.loads:
                if tot_load == 0.0:
                    load.weight = 1.0 / len(bus.loads)
                else:
                    load.weight = load.pload/tot_load

        self.assembled = 1

    def createYbusComplex(self):
        from uqgrid.models.network import createYbusComplex
        self.ybus_spa = createYbusComplex(self)


        """ Bizarre wasteful numpy matrix"""
        ybus_mat = np.zeros(
             (self.nbuses, self.max_con + 1), dtype=np.complex128)

        for i in range(self.nbuses):
            ybus_mat[i, 0] = self.ybus_spa[i, i]
            for j in range(self.graph_mat[i, 0]):
                to_bus = self.graph_mat[i, 1 + j]
                ybus_mat[i, j + 1] = self.ybus_spa[i, to_bus]

        self.ybus_mat = ybus_mat

    def ybus_complex2real(self):
        from uqgrid.models.network import realify_ybus
        self.rybus = realify_ybus(self)

    # For exciters and governors, these are always associated to a generator.
    # Associated generator must be provided.
    # Note: since every exciter/governor must be preceded by a generator in the
    # dynamic elements list, we can initialize those independently using the results
    # of the initialized generator.

    def add_exc(self, gen, exc):
        assert isinstance(gen, DynamicGenerator)
        self.exc.append(exc)
        gen.attach_exciter(exc)
        self.add_device(self.exc[-1])
        exc.set_bus(gen.bus)

    def add_gov(self, gen, gov, secondary_gen=None):
        assert isinstance(gen, DynamicGenerator)
        if gen.governor:
            raise ValueError("Generator already has a governor.")
        if secondary_gen is not None:
            if not isinstance(secondary_gen, DynamicGenerator):
                raise TypeError("Secondary governor target must be a dynamic generator.")
            if secondary_gen is gen:
                raise ValueError("Secondary governor target must differ from the primary.")
            if secondary_gen.governor:
                raise ValueError("Secondary generator already has a governor.")
            if not hasattr(gov, "secondary_output_offset"):
                raise ValueError("Governor does not define a secondary output.")
            secondary_offset = int(gov.secondary_output_offset)
            if secondary_offset <= 0 or secondary_offset >= gov.alg_dim:
                raise ValueError("Governor secondary output offset is invalid.")
        self.gov.append(gov)
        gen.attach_governor(gov)
        gov.primary_generator = gen
        gov.secondary_generator = secondary_gen
        if secondary_gen is not None:
            secondary_gen.attach_governor(gov)
        self.add_device(self.gov[-1])
        gov.set_bus(gen.bus)

    def add_pss(self, gen, pss):
        assert isinstance(gen, DynamicGenerator)
        assert isinstance(pss, Stabilizer)
        if str(pss.id_tag).strip() != str(gen.id_tag).strip():
            raise ValueError("Stabilizer and generator IDs must match.")
        if gen.stabilizer:
            raise ValueError("Generator already has a stabilizer.")
        if not gen.exciter:
            raise ValueError("Stabilizer requires an attached exciter.")
        self.pss.append(pss)
        gen.attach_stabilizer(pss)
        pss.generator = gen
        pss.exciter = gen.exciter
        self.add_device(pss)
        pss.set_bus(gen.bus)

    def add_mot(self, load, mot):
        assert isinstance(load, Load)
        self.mot.append(mot)
        self.add_device(self.mot[-1])
        mot.set_bus(load.bus)

    def add_COI(self):
        coi_obj = COI()
        self.COI.append(coi_obj)
        self.add_device(self.COI[-1])

    def initialize(self):
        ng = len(self.gendyn)
        dif = self.num_dof_dif

        self.gen_pm_ref_idx = np.zeros(ng, dtype=np.int32)
        self.gen_efd_ref_idx = np.zeros(ng, dtype=np.int32)
        self.gen_pm_out_idx = np.zeros(ng, dtype=np.int32)
        self.gen_efd_out_idx = np.zeros(ng, dtype=np.int32)

        self.gen_pm_ctrl_col = np.full(ng, -1, dtype=np.int32)
        self.gen_efd_ctrl_col = np.full(ng, -1, dtype=np.int32)

        self.gov_devices = []
        self.exc_devices = []
        self.pss_devices = []

        for gi, gen in enumerate(self.gendyn):
            gen.device_index = gi
            gen.has_governor = False
            gen.has_exciter = False

            self.gen_pm_ref_idx[gi] = gen.dif_ptr + 6
            self.gen_efd_ref_idx[gi] = gen.dif_ptr + 7
            self.gen_pm_out_idx[gi] = dif + gen.alg_ptr + 4
            self.gen_efd_out_idx[gi] = dif + gen.alg_ptr + 5

        for gov in self.gov:
            primary = getattr(gov, "primary_generator", None)
            primary_index = int(getattr(primary, "device_index", -1))
            if (
                primary_index < 0
                or primary_index >= ng
                or self.gendyn[primary_index] is not primary
                or primary.governor is not gov
            ):
                raise ValueError("Governor primary-generator attachment is inconsistent.")

            primary.has_governor = True
            gov.gen_index = primary_index
            gov.w_idx = primary.dif_ptr + 4
            primary_column = dif + gov.alg_ptr
            self.gen_pm_ctrl_col[primary_index] = primary_column
            self.gov_devices.append(gov)

            secondary = getattr(gov, "secondary_generator", None)
            if secondary is not None:
                secondary_index = int(getattr(secondary, "device_index", -1))
                if (
                    secondary_index < 0
                    or secondary_index >= ng
                    or self.gendyn[secondary_index] is not secondary
                    or secondary.governor is not gov
                ):
                    raise ValueError(
                        "Governor secondary-generator attachment is inconsistent."
                    )
                secondary_offset = int(gov.secondary_output_offset)
                secondary_column = dif + gov.alg_ptr + secondary_offset
                if (
                    secondary_index == primary_index
                    or secondary_column == primary_column
                ):
                    raise ValueError(
                        "Governor primary and secondary outputs must be distinct."
                    )
                secondary.has_governor = True
                self.gen_pm_ctrl_col[secondary_index] = secondary_column

        for exc in self.exc:
            mapped = False
            for gi, gen in enumerate(self.gendyn):
                if gen.exciter is exc:
                    gen.has_exciter = True
                    exc.gen_index = gi
                    efd_idx = exc.efd_idx if hasattr(exc, "efd_idx") else 2
                    if getattr(exc, "output_is_algebraic", False):
                        self.gen_efd_ctrl_col[gi] = dif + exc.alg_ptr + efd_idx
                    else:
                        self.gen_efd_ctrl_col[gi] = exc.dif_ptr + efd_idx
                    self.exc_devices.append(exc)
                    mapped = True
                    break
            if not mapped:
                raise AssertionError("Exciter is not attached to any generator")

        for pss in self.pss:
            gen = pss.generator
            exc = pss.exciter
            if gen.stabilizer is not pss or gen.exciter is not exc:
                raise AssertionError("Stabilizer attachment is inconsistent")
            pss.gen_index = gen.device_index
            pss.w_idx = gen.dif_ptr + 4
            output_offset = int(pss.output_offset)
            if output_offset < 0 or output_offset >= pss.alg_dim:
                raise ValueError("Stabilizer output offset is invalid.")
            exc.pss_input_idx = dif + pss.alg_ptr + output_offset
            self.pss_devices.append(pss)

        self.gov_mask = np.array([1.0 if gen.has_governor else 0.0
                                  for gen in self.gendyn], dtype=np.float64)
        self.exc_mask = np.array([1.0 if gen.has_exciter else 0.0
                                  for gen in self.gendyn], dtype=np.float64)

        self.p_m_ctrl_aligned = np.zeros(ng, dtype=np.float64)
        self.e_fd_ctrl_aligned = np.zeros(ng, dtype=np.float64)

        for gen in self.gendyn:
            ap = dif + gen.alg_ptr
            gen.pm_idx = ap + 4
            gen.set_pm_idx(ap + 4)
            gen.efd_idx = ap + 5
            gen.set_efd_idx(ap + 5)

        self.init_flag = True
        self.first_jacobian_evaluation = True

    # Tools

    def device_to_global(self, dev, dev_idx):
        assert isinstance(dev, DeviceModel)
        if dev_idx < dev.dif_dim:
            return dev.dif_ptr + dev_idx
        else:
            return self.num_dof_dif + dev.alg_ptr + (dev_idx - dev.dif_dim)

    def survey_dynamic_models(self):
        for model in self.devices:
            logger.info(
                "Model %d. Bus: %d. Type: %s. diff_ptr: %d. alg_ptr: %d",
                model.ndev,
                model.bus,
                model.model_type,
                model.dif_ptr,
                model.alg_ptr,
            )
            
    def create_bus_to_gen_map(self):
        """
        Creates a mapping from bus numbers to generator indices.
        
        Returns:
            list of lists: bus_to_gen[bus_idx] contains the indices of generators connected to bus_idx.
                           For example, if bus_to_gen[3] = [10, 20], it means generators at 
                           indices 10 and 20 in self.gens are connected to bus 3.
        """
        bus_to_gen = [[] for _ in range(self.nbuses)]
        
        for gen_idx, gen in enumerate(self.gens):
            bus_to_gen[gen.bus].append(gen_idx)
        
        return bus_to_gen

    def add_ext2int(self, dictionary):
        assert len(dictionary) == self.nbuses
        self.ext2int = dictionary

    def get_loadvec(self):
        """ returns vector of size 2*nbus with total load consumption """
        pload = np.zeros(2*self.nbuses)
        for load in self.loads:
            pload[2*load.bus] -= load.pload
            pload[2*load.bus + 1] += load.qload

        return pload

    def set_load_parameters(self, par_vec):
        assert par_vec.shape[0] == self.nloads
        for i in range(self.nloads):
            self.loads[i].set_alpha(par_vec[i])

    def get_load_pq(self):
        """Returns two numpy arrays containing the real and reactive power load values.
        
        Returns:
            tuple: (p_load, q_load) where each is a numpy array of length nloads
        """
        import numpy as np
        p_load = np.zeros(self.nloads)
        q_load = np.zeros(self.nloads)
        
        for i, load in enumerate(self.loads):
            p_load[i] = load.pload
            q_load[i] = load.qload
            
        return p_load, q_load

    def set_load_pq(self, p_load, q_load):
        """Sets the real and reactive power load values.
        
        Args:
            p_load (numpy.ndarray): Array of real power load values
            q_load (numpy.ndarray): Array of reactive power load values
        """
        import numpy as np
        assert len(p_load) == self.nloads, f"p_load length ({len(p_load)}) must match nloads ({self.nloads})"
        assert len(q_load) == self.nloads, f"q_load length ({len(q_load)}) must match nloads ({self.nloads})"
        
        for i, load in enumerate(self.loads):
            load.pload = p_load[i]
            load.qload = q_load[i]

    def get_gen_pq(self):
        """Returns two numpy arrays containing the scheduled real and reactive power generation values.
        
        Returns:
            tuple: (p_gen, q_gen) where each is a numpy array of length ngens
        """
        p_gen = np.zeros(self.ngens)
        q_gen = np.zeros(self.ngens)
        
        for i, gen in enumerate(self.gens):
            p_gen[i] = gen.psch
            q_gen[i] = gen.qsch
            
        return p_gen, q_gen

    def set_gen_pq(self, p_gen, q_gen):
        """Sets the scheduled real and reactive power generation values.
        
        Args:
            p_gen (numpy.ndarray): Array of real power generation values
            q_gen (numpy.ndarray): Array of reactive power generation values
        """
        assert len(p_gen) == self.ngens, f"p_gen length ({len(p_gen)}) must match ngens ({self.ngens})"
        assert len(q_gen) == self.ngens, f"q_gen length ({len(q_gen)}) must match ngens ({self.ngens})"
        
        for i, gen in enumerate(self.gens):
            gen.psch = p_gen[i]
            gen.qsch = q_gen[i]

    def get_pgen_bounds(self):
        """Returns two numpy arrays containing the real power generation lower and upper bounds.
        
        Returns:
            tuple: (pg_lb, pg_ub) where each is a numpy array of length ngens
        """
        pg_lb = np.zeros(self.ngens)
        pg_ub = np.zeros(self.ngens)
        
        for i, gen in enumerate(self.gens):
            pg_lb[i] = gen.pglb
            pg_ub[i] = gen.pgub
            
        return pg_lb, pg_ub

    def set_pgen_bounds(self, pg_lb, pg_ub):
        """Sets the real power generation lower and upper bounds.
        
        Args:
            pg_lb (numpy.ndarray): Array of real power generation lower bounds
            pg_ub (numpy.ndarray): Array of real power generation upper bounds
        """
        assert len(pg_lb) == self.ngens, f"pg_lb length ({len(pg_lb)}) must match ngens ({self.ngens})"
        assert len(pg_ub) == self.ngens, f"pg_ub length ({len(pg_ub)}) must match ngens ({self.ngens})"
        
        for i, gen in enumerate(self.gens):
            gen.pglb = pg_lb[i]
            gen.pgub = pg_ub[i]

    def get_qgen_bounds(self):
        """Returns two numpy arrays containing the reactive power generation lower and upper bounds.
        
        Returns:
            tuple: (qg_lb, qg_ub) where each is a numpy array of length ngens
        """
        qg_lb = np.zeros(self.ngens)
        qg_ub = np.zeros(self.ngens)
        
        for i, gen in enumerate(self.gens):
            qg_lb[i] = gen.qglb
            qg_ub[i] = gen.qgub
            
        return qg_lb, qg_ub

    def set_qgen_bounds(self, qg_lb, qg_ub):
        """Sets the reactive power generation lower and upper bounds.
        
        Args:
            qg_lb (numpy.ndarray): Array of reactive power generation lower bounds
            qg_ub (numpy.ndarray): Array of reactive power generation upper bounds
        """
        assert len(qg_lb) == self.ngens, f"qg_lb length ({len(qg_lb)}) must match ngens ({self.ngens})"
        assert len(qg_ub) == self.ngens, f"qg_ub length ({len(qg_ub)}) must match ngens ({self.ngens})"
        
        for i, gen in enumerate(self.gens):
            gen.qglb = qg_lb[i]
            gen.qgub = qg_ub[i]

    def get_gen_properties(self):
        """Returns a dictionary containing generator properties.
        
        Returns:
            dict: Dictionary with generator properties including:
                - 'p_gen': scheduled real power generation
                - 'q_gen': scheduled reactive power generation
                - 'pg_lb': real power generation lower bound
                - 'pg_ub': real power generation upper bound
                - 'qg_lb': reactive power generation lower bound
                - 'qg_ub': reactive power generation upper bound
                - 'mbase': machine base MVA
                - 'bus': bus number for each generator
        """
        p_gen, q_gen = self.get_gen_pq()
        pg_lb, pg_ub = self.get_pgen_bounds()
        qg_lb, qg_ub = self.get_qgen_bounds()
        
        mbase = np.array([gen.mbase for gen in self.gens])
        bus = np.array([gen.bus for gen in self.gens])
        
        return {
            'p_gen': p_gen,
            'q_gen': q_gen,
            'pg_lb': pg_lb,
            'pg_ub': pg_ub,
            'qg_lb': qg_lb,
            'qg_ub': qg_ub,
            'mbase': mbase,
            'bus': bus
        }

    def get_branch_properties(self):
        """Returns a dictionary containing branch properties.
        
        Returns:
            dict: Dictionary with branch properties including:
                - 'fr': from bus number for each branch
                - 'to': to bus number for each branch
                - 'r': resistance (p.u.)
                - 'x': reactance (p.u.)
                - 'sh': shunt reactance (p.u.)
                - 'tap': tap ratio
                - 'shift': phase shift
                - 'rateA': line rating A (MVA)
                - 'rateB': line rating B (MVA)
                - 'rateC': line rating C (MVA)
        """
        fr = np.array([branch.fr for branch in self.branches])
        to = np.array([branch.to for branch in self.branches])
        r = np.array([branch.r for branch in self.branches])
        x = np.array([branch.x for branch in self.branches])
        sh = np.array([branch.sh for branch in self.branches])
        tap = np.array([branch.tap for branch in self.branches])
        shift = np.array([branch.shift for branch in self.branches])
        rateA = np.array([branch.rateA for branch in self.branches])
        rateB = np.array([branch.rateB for branch in self.branches])
        rateC = np.array([branch.rateC for branch in self.branches])
        
        return {
            'fr': fr,
            'to': to,
            'r': r,
            'x': x,
            'sh': sh,
            'tap': tap,
            'shift': shift,
            'rateA': rateA,
            'rateB': rateB,
            'rateC': rateC
        }

    def get_branch_ratings(self):
        """Returns three numpy arrays containing the branch ratings (A, B, C).
        
        Returns:
            tuple: (rateA, rateB, rateC) where each is a numpy array of length nbranches
        """
        rateA = np.array([branch.rateA for branch in self.branches])
        rateB = np.array([branch.rateB for branch in self.branches])
        rateC = np.array([branch.rateC for branch in self.branches])
        
        return rateA, rateB, rateC

    def set_branch_ratings(self, rateA, rateB, rateC):
        """Sets the branch ratings (A, B, C).
        
        Args:
            rateA (numpy.ndarray): Array of line rating A values (MVA)
            rateB (numpy.ndarray): Array of line rating B values (MVA)
            rateC (numpy.ndarray): Array of line rating C values (MVA)
        """
        assert len(rateA) == self.nbranches, f"rateA length ({len(rateA)}) must match nbranches ({self.nbranches})"
        assert len(rateB) == self.nbranches, f"rateB length ({len(rateB)}) must match nbranches ({self.nbranches})"
        assert len(rateC) == self.nbranches, f"rateC length ({len(rateC)}) must match nbranches ({self.nbranches})"
        
        for i, branch in enumerate(self.branches):
            branch.rateA = rateA[i]
            branch.rateB = rateB[i]
            branch.rateC = rateC[i]

    def network_distance(self, bus_fr, bus_to, distance="shortest_path"):

        if distance == "shortest_path":
            # do I really need to do this to import it?
            from .network import distance_graph
            return distance_graph(self.graph, bus_fr, bus_to)
        elif distance == "resistance":
            from .network import distance_resistance
            return distance_resistance(self.graph, bus_fr, bus_to)
        else:
            raise ("Network distance not implemented.")
    # IO

    def busmag_idx_set(self):
        """ Returns list of bus magnitude indexes """
        ptr = self.num_dof_alg + self.num_dof_dif
        return [2*i + ptr for i in range(self.nbuses)]

    def busang_idx_set(self):
        """ Returns list of bus angle indexes """
        ptr = self.num_dof_alg + self.num_dof_dif
        return [2*i + 1 + ptr for i in range(self.nbuses)]

    def genspeed_idx_set(self):
        """ Returns list of generator speed deviations """
        return [gen.dif_ptr + 4 for gen in self.gendyn]

    def coi_idx(self):
        if not self.COI:
            return None
        else:
            return self.num_dof_dif + self.COI[0].alg_ptr

    def idx_to_description(self, idx_num):

        dif_size = self.num_dof_dif
        alg_size = self.num_dof_alg
        pow_size = 2*self.nbuses

        assert idx_num < alg_size + dif_size + pow_size

        if idx_num < dif_size:
            for model in self.devices:
                dev_ptr = model.dif_ptr
                dev_ptr_end = model.dif_ptr + model.dif_dim
                if dev_ptr <= idx_num <= dev_ptr_end:
                    logger.info(
                        "Index %g pertains to a %s in bus %d. Dynamic state number: %d.",
                        idx_num,
                        model.model_type,
                        model.bus,
                        idx_num - dev_ptr,
                    )
        elif idx_num > alg_size + dif_size:
            logger.info("Voltage variable.")
        else:
            for model in self.devices:
                dev_ptr = model.alg_ptr
                dev_ptr_end = model.alg_ptr + model.alg_dim
                if dev_ptr <= idx_num <= dev_ptr_end:
                    logger.info(
                        "Index %g pertains to a %s in bus %d. Algebraic state number: %d.",
                        idx_num,
                        model.model_type,
                        model.bus,
                        idx_num - dev_ptr,
                    )

    def export_state_metadata(self, filename='state_metadata.json'):
        import json
        metadata = {}
        dif_size = self.num_dof_dif
        alg_size = self.num_dof_alg
        total_size = dif_size + alg_size + 2 * self.nbuses
        
        # Track current index in state vector
        state_idx = 0
        
        # Process differential states
        for device in self.devices:
            model_name = device.__class__.__name__
            device_id = device.id_tag
            
            # Handle differential states
            for i in range(device.dif_dim):
                # Get state name if available, otherwise use generic name
                if hasattr(device, 'state_list') and i < len(device.state_list):
                    state_name = device.state_list[i]
                else:
                    state_name = f"state_{i}"
                    
                metadata[str(state_idx)] = {
                    'type': 'Differential',
                    'model': model_name,
                    'device_id': device_id,
                    'state_name': state_name,
                    'description': f"{model_name} {device_id} {state_name}"
                }
                state_idx += 1
        
        # Process algebraic states
        for device in self.devices:
            model_name = device.__class__.__name__
            device_id = device.id_tag
            
            # Handle algebraic states
            for i in range(device.alg_dim):
                # Get state name if available, otherwise use generic name
                if hasattr(device, 'state_list') and (i + device.dif_dim) < len(device.state_list):
                    state_name = device.state_list[i + device.dif_dim]
                else:
                    state_name = f"alg_state_{i}"
                    
                metadata[str(state_idx)] = {
                    'type': 'Algebraic',
                    'model': model_name,
                    'device_id': device_id,
                    'state_name': state_name,
                    'description': f"{model_name} {device_id} {state_name}"
                }
                state_idx += 1
        
        # Process network voltages - real and imaginary parts
        for i, bus in enumerate(self.buses):
            bus_num = bus.id  # Use the proper attribute (external ID)
            
            # Real part
            metadata[str(state_idx)] = {
                'type': 'Network Voltage',
                'bus_num': bus_num,
                'component': 'real',
                'state_name': 'vr',
                'description': f"Bus {bus_num} voltage real part"
            }
            state_idx += 1
            
            # Imaginary part
            metadata[str(state_idx)] = {
                'type': 'Network Voltage',
                'bus_num': bus_num,
                'component': 'imaginary',
                'state_name': 'vi',
                'description': f"Bus {bus_num} voltage imaginary part"
            }
            state_idx += 1
        
        with open(filename, 'w') as f:
            json.dump(metadata, f, indent=4)

    # network plot

    def plot_network(self, ax=None, with_labels=False, **kwargs):
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("plot_network requires matplotlib to be installed.") from exc

        fig = None
        if ax is None:
            fig, ax = plt.subplots()

        if self.geo_flag == True:
            pos = {i: self.substations[self.bus2sub[i]] for i in range(self.nbuses)}
            nx.draw(self.graph, pos=pos, ax=ax, with_labels=with_labels, **kwargs)
        else:
            nx.draw(self.graph, ax=ax, with_labels=with_labels, **kwargs)

        return fig, ax

    def add_geo(self, substations, bus2sub):
        self.substations = substations
        self.bus2sub = bus2sub
        self.geo_flag = True
