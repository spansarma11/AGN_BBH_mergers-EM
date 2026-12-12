import numpy as np

from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.integrate import simpson, cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.special import erfinv
from scipy.special import erf
import os

import h5py

import warnings

import pagn.constants as ct
from pagn import Thompson, Sirko

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S", force=True)

logger = logging.getLogger(__name__)

import time



"""
Outflow emission Luminosity & Energy
"""


def L_w_func(eta_w, Mdot_BHL, v_w):
    return eta_w*Mdot_BHL*v_w**2

def Mdot_BHL_func(M_bh, rho_mp, v_k):
    return (4*np.pi*ct.G**2*M_bh**2*rho_mp)/v_k**3

def rho_disk_func(rho_mp, h, H):
    return rho_mp*np.exp(-h**2/(2*H**2))

def P_disk_func(rho_disk, T_disk):  #rho_mp=None, h=None, H=None
    #if rho_disk==None:
        #if h is not None and H is not None and rho_mp is not None:
            #rho_disk = rho_disk_func(rho_mp, h, H)
        #else:
            #raise ValueError("Provide values to calculate rho_disk")

    return (rho_disk/ct.mproton)*ct.Kb*T_disk

def Mass_s_func(rho_mp, H, R_s):
    return 4*np.pi*rho_mp*(np.sqrt(np.pi/2)*H**3*erf(R_s/(np.sqrt(2)*H))-H**2*R_s*np.exp(-R_s**2/(2*H**2)))

def v_rs_func(R_s, R_rs, v_s, v_w):
    return 4/3*(R_s/R_rs)**2*v_s-1/3*v_w

def v_s_func(momentum, Mass_s):
    return momentum/Mass_s

def Pin_func(int_en, R_s, R_rs):
    return int_en/(2*np.pi*(R_s**3-R_rs**3))

def Mdot_w_func(L_w, v_w):
    return 2*L_w/v_w**2

def L_th_w_func(R_s, rho_disk, v_s):
    return 9/8*np.pi*R_s**2*4*rho_disk*v_s**3


def deriv(t, state):
    momentum, int_en, R_s, R_rs = state
    #print(f"time: {t}, time in days: {t/60/60/24}, momentum: {momentum}, int_en: {int_en}, R_s: {R_s}, R_rs: {R_rs}")
    if time.perf_counter() - start > 60*5:
        raise ValueError("ODE solver is taking too long")
    #print(R_s, R_rs, t)
    if R_s <=0 or R_rs <=0 or int_en <=0 or (R_s-R_rs)/R_s < 1e-15:
        raise ValueError(f"One of R_s = {R_s}, R_rs = {R_rs}, int_en = {int_en} and relative shell thickness = {(R_s-R_rs)/R_s} is unphysical at t={t}")
    #Use global variables for T_mp, rho_mp, H, M_bh, v_w, eta_w, v_k
    P_in = Pin_func(int_en, R_s, R_rs)
    rho_disk = rho_disk_func(rho_mp, R_s, H)
    T_disk = T_mp
    P_disk = P_disk_func(rho_disk, T_disk)
    Mass_s = Mass_s_func(rho_mp, H, R_s)
    if Mass_s < 1e10:
        warnings.warn(f"Possible Error of low Mass of shocked matter {Mass_s}")
    M_tot = M_bh + Mass_s/2
    v_s = v_s_func(momentum, Mass_s)
    v_rs = v_rs_func(R_s, R_rs, v_s, v_w)
    
    dmom_dt = 4*np.pi*R_s**2*(P_in - P_disk) - (ct.G*M_tot*Mass_s)/R_s**2
    dR_s_dt = v_s
    dR_rs_dt = v_rs
    dint_en_dt = 1/2*Mdot_w*(1-v_rs/v_w)*(v_w**2-(R_s/R_rs)**4*v_s**2) - 4*np.pi*R_s**2*P_in*v_s
    
    return [dmom_dt, dint_en_dt, dR_s_dt, dR_rs_dt]

#"Calculation of timescales and breakout emissions"
def R_ph_func(H, rho_mp):
    return H*np.sqrt(2)*erfinv(1-25/(H*rho_mp)*np.sqrt(2/np.pi))

def tau_m_func(R, rho_mp, H):
    return -0.04*H*rho_mp*np.sqrt(np.pi/2)*(erf(R/(np.sqrt(2)*H))-1)

def emission_dur_func(rho_mp, H, R_ph, R_bo):
    return 0.04*rho_mp/ct.c*(H**2*(np.exp(-R_bo**2/(2*H**2))-np.exp(-R_ph**2/(2*H**2)))+R_bo*H*(erf(R_bo/(H*np.sqrt(2)))-erf(R_ph/(H*np.sqrt(2)))))





"""
Jet Head Emission properties calculation
"""
def L_jet_func(eta_j, Mdot_BHL):
    return eta_j*Mdot_BHL*ct.c**2

def beta_h_func(beta_j, L_tilde):
    return beta_j/(1+L_tilde**(-1/2))

def sigma_j_func(z, theta):
    return np.pi*z**2*theta**2

def L_tilde_func(rho_mp, L_j, z, theta):
    rho_disk = rho_disk_func(rho_mp, z, H)
    sigma_j = sigma_j_func(z, theta)
    #print(rho_disk, sigma_j, z/1e11)
    return L_j/(sigma_j*rho_disk*ct.c**3)

def deriv_jet_head(t_z, state_z):
    z = state_z[0]
    if z<=0:
        raise ValueError(f"z = {z} is unphysical at t={t_z}")
    L_tilde = L_tilde_func(rho_mp_jet_head, L_j_jet_head, z, theta_jet_head)
    beta_h = beta_h_func(beta_j_jet_head, L_tilde)
    dz_dt = beta_h*ct.c
    return [dz_dt]

def L_jet_head_func(rho_mp, z, beta_h, theta, H):
    rho_disk = rho_disk_func(rho_mp, z, H)
    sigma_j = sigma_j_func(z, theta)
    return sigma_j*rho_disk*beta_h**3*ct.c**3

"""
Jet Head Luminosity Calculations
"""
a_rad_cons = 4*ct.sigmaSB/ct.c

def T_BB_jet_head_bo_func(rho_mp, beta_h):
    return (18/(7*a_rad_cons)*rho_mp*beta_h**2*ct.c**2)**0.25

def eta_coupling_par_func(temp_bb, t_bo, rho_mp):
    n_bb = a_rad_cons*temp_bb**4/(3*ct.Kb*temp_bb)
    ndot_ph = 3.5e36*rho_mp**2*temp_bb**(-0.5)
    return n_bb/(t_bo*ndot_ph)

def xi_bo_func(rho_mp, temp):
    ymax = 3*(rho_mp/1e-6)**(-0.5)*(temp/(100*11604.5250061657))**(9/4)
    return max(1, 1/2*np.log(ymax)*(1.6+np.log(ymax)))

def T_jet_head_bo_func(t_bo, rho_mp, beta_h):
    temp_bb = T_BB_jet_head_bo_func(rho_mp, beta_h)
    eta_coupling = eta_coupling_par_func(temp_bb, t_bo, rho_mp)
    xi_bo = xi_bo_func(rho_mp, temp_bb)
    if eta_coupling<=1:
        temp_jet_head_compton = temp_bb
    else:
        temp_jet_head_compton = temp_bb*eta_coupling**2/xi_bo**2
    return [min(temp_jet_head_compton, 100*1000*11604.5250061657), eta_coupling<=1]   #If true, then BB spectrum, otherwise Wiens Spectrum

def sed_bb(nu, temp_breakout, L_breakout):
    """
    The spectral distribution of luminosity for the low velocity nonrelativistic case.
    In this case, as the velocity of the forward is shock is low, there is time to produce
    enough photons via free-free emission for the radiation to be in thermal equilibrium.
    Therefore, the radiation can be characterised by a blackbody radiation and thus estimated
    using the Planck's distribution spectrum.
    We calculate the distribution using the same logic as above.


    """
    spect_rad = (2*ct.h/ct.c**2)*nu**3*(1/(np.exp((ct.h*nu)/(ct.Kb*temp_breakout))-1))  ## The spectral radiance formula for Planck 's distribution spectrum
    norm_factor = (2*ct.h/ct.c**2)*(ct.Kb*temp_breakout/ct.h)**4*(np.pi**4/15)   ## Normalisation factor of the spectral radiance obtained by integrating the spectral radiance from 0 to inf wrt frequency
    return nu*L_breakout*spect_rad/norm_factor

def sed_wien(nu, temp_breakout, L_breakout):
    """
    The spectral distribution of luminosity for the relatively high velocity nonrelatvisitic case.
    As mentioned in Tagawa et al 2023. in this regime, the radiation is not in thermal equilibrium as the photons
    produced by free-free emission is less than required. The distribution is characterised by a Wien distribution spectrum.
    We calculate the distribution of the thermal luminosity by distributing the power of the breakout luminosity accross the frequency domain.
    We use the idea that the integral of L_nu from 0 to infinity should be equal to the the breakout luminosity.
    """
    spect_rad = (2*ct.h/ct.c**2)*nu**3*(np.e**(-(ct.h*nu)/(ct.Kb*temp_breakout)))  ## The spectral radiance formula for Wien's distribution spectrum
    norm_factor = (2*ct.h/ct.c**2)*6*(ct.Kb*temp_breakout/ct.h)**4   ## Normalisation factor of the spectral radiance obtained by integrating the spectral radiance from 0 to inf wrt frequency
    return nu*L_breakout*spect_rad/norm_factor   ## returns in erg/s
    #return L_breakout*(h*nu/(kb*temp_breakout))**4*(np.exp(-(h*nu/(kb*temp_breakout))))/6

def temp_bb_c_func(E_c, V_c):
    return (E_c/(2*a_rad_cons*V_c))**0.25

final_store = {}
with h5py.File("kmeans1_merger_population.h5", "r") as f:
    keys_list = sorted(list(f.keys()), key=float)
    for smbh_id in keys_list:
        grp = f[smbh_id]
        logmbh = np.float64(grp.attrs["LOGMBH"])
        logedd = np.float64(grp.attrs["LOGLEDDRatio"])
        num_mergers = int(grp.attrs["num_mergers"])
        loglbol = np.float64(grp.attrs["LOGLBOL"])

        if num_mergers == 0:
            final_store[np.int64(smbh_id)] = np.array([logmbh, logedd, num_mergers, loglbol], dtype=object,)

        else:
            merger_dict = {}
            for key, value in grp['mergers'].items():
                merger_dict[key] = value[()]

            final_store[np.int64(smbh_id)] = np.array([logmbh, logedd, num_mergers, loglbol, merger_dict], dtype=object,)

keys_list = sorted(list(final_store.keys()), key=float)


jet_outflow_props = {}
for key in keys_list:
    if final_store[key][2]==0:
        continue
    logger.info(f"Running for {key}")
    logger.info(f"###Disk Properties Calculation###")
    smbh_mass = 10**final_store[key][0]
    le = 10**final_store[key][1]
    
    SG = Sirko.SirkoAGN(Mbh = smbh_mass*ct.MSun, le = le, alpha = 0.01, eps = 0.1)
    SG.solve_disk(N=1e4)
    
    rho_interp = interp1d(SG.R, SG.rho, kind='linear')
    
    T_interp = interp1d(SG.R, SG.T, kind='linear')
    
    h_interp = interp1d(SG.R, SG.h, kind='linear')
    
    logger.info(f"###Running Jet Outflow emission Properties###")
    jet_outflow_props[key] = {}
    for i in range(final_store[key][2]):
        if final_store[key][2]==1:
            id_val = final_store[key][4]['id_num'][i]
            v_k = final_store[key][4]['v_kick'][()]*1000
            M_bh = final_store[key][4]['mass_final'][()]*ct.MSun
            t_BHL = ct.G*M_bh/v_k**3
            fr = final_store[key][4]['bin_orb_a'][()]/2
            v_w_val = 3e8
            eta_w_val = 1.0
        else:
            id_val = final_store[key][4]['id_num'][i]
            v_k = final_store[key][4]['v_kick'][i]*1000
            M_bh = final_store[key][4]['mass_final'][i]*ct.MSun
            t_BHL = ct.G*M_bh/v_k**3
            fr = final_store[key][4]['bin_orb_a'][i]/2
            v_w_val = 3e8
            eta_w_val = 1.0
        
        logger.info(f"Running for id_val = {id_val}, located at fr = {fr}")
        
    
        rho_query = rho_interp(SG.Rs*fr)
        logger.info(rho_query)
    
        T_query = T_interp(SG.Rs*fr)
        logger.info(T_query)
    
        h_query = h_interp(SG.Rs*fr)
        logger.info(h_query)
    
        #Jet Outflow Emission Calculation
        #Use global variables for T_mp, rho_mp, H, M_bh, v_w, eta_w, v_k
        eta_w = eta_w_val #0.63
        v_w = v_w_val
        rho_mp = rho_query
        T_mp = T_query
        H = h_query
    
        Mdot_BHL = Mdot_BHL_func(M_bh, rho_mp, v_k)
        L_w = L_w_func(eta_w, Mdot_BHL, v_w)
        Mdot_w = Mdot_w_func(L_w, v_w)
    
        sol_jet_outflow = None
        for ind_t0 in np.arange(1, 11):
            start = time.perf_counter()
            t0   = 100.0*ind_t0
            Rs0  = v_w * t0
            Rrs0 = 0.8 * Rs0
            Ms0  = Mass_s_func(rho_mp, H, Rs0)
            mom0 = Ms0 * v_w
            Ein0 = L_w * t0
    
            state0_jet_outflow = [mom0, Ein0, Rs0, Rrs0]
    
            t_start_jet_outflow = t0
            t_end_jet_outflow = 200 * 86400   # integrate for ~100 days
            t_eval_jet_outflow = np.logspace(np.log10(t_start_jet_outflow), np.log10(t_end_jet_outflow), 10000)
            t_eval_jet_outflow[0], t_eval_jet_outflow[-1] = t_start_jet_outflow, t_end_jet_outflow
            try:
                sol_jet_outflow = solve_ivp(deriv, (t_start_jet_outflow, t_end_jet_outflow), state0_jet_outflow, t_eval = t_eval_jet_outflow, method = 'RK45', rtol = 1e-6, atol = 1e-10, max_step = 5000)
                if sol_jet_outflow.success:
                    break
                #while (not sol_jet_outflow.success) and ind_t0<10:
                    #t0   = 100.0*ind_t0
                    #Rs0  = v_w * t0
                    #Rrs0 = 0.8 * Rs0
                    #Ms0  = Mass_s_func(rho_mp, H, Rs0)
                    #mom0 = Ms0 * v_w
                    #Ein0 = L_w * t0
    
                    #state0_jet_outflow = [mom0, Ein0, Rs0, Rrs0]
    
                    #t_start_jet_outflow = t0
                    #t_end_jet_outflow = 200 * 60*60*24 #200 days run
                    #t_eval_jet_outflow = np.logspace(np.log10(t_start_jet_outflow), np.log10(t_end_jet_outflow), 100000)
                    #i+=1
                    #sol_jet_outflow = solve_ivp(deriv, (t_start_jet_outflow, t_end_jet_outflow), state0_jet_outflow, t_eval = t_eval_jet_outflow, method = 'RK45', rtol = 1e-6, atol = 1e-10, max_step = 5000)
            except Exception as e:
                logger.info(f"An error occurred: {e} at t iteration = {t0}")
    
        if (sol_jet_outflow is None) or (not sol_jet_outflow.success):
            logger.info(f"Solver did not work")
            continue
    
        logger.info(f"Worked for initial time: {t0}")
    
        momentum_result = sol_jet_outflow.y[0]
        int_en_result = sol_jet_outflow.y[1]
        R_s_result = sol_jet_outflow.y[2]
        R_rs_result = sol_jet_outflow.y[3]
        t_jet_outflow_result = sol_jet_outflow.t
    
        R_s_result_interp = interp1d(t_jet_outflow_result, R_s_result, kind='linear')
        t_jet_ouftlow_result_interp = interp1d(R_s_result, t_jet_outflow_result, kind='linear')
            
    
        mass_s_result = []
        for rad in R_s_result:
            mass_s_result.append(Mass_s_func(rho_mp, H, rad))
    
        mass_s_result = np.array(mass_s_result)
        rho_disk = rho_disk_func(rho_mp, R_s_result, H)
        v_s_result = momentum_result/mass_s_result
        L_th_w = L_th_w_func(R_s_result, rho_disk, v_s_result)
        E_th_w = cumulative_trapezoid(L_th_w, x=t_jet_outflow_result)
    
    
        ###Calculating the jet outflow timescales
        R_ph_jet_outflow = None
        t_ph_jet_outflow = None
        tau_m_jet_outflow_results = tau_m_func(R_s_result, rho_mp, H)
        R_ph_jet_outflow = R_ph_func(H, rho_mp)
        try:
            t_ph_jet_outflow = t_jet_ouftlow_result_interp(R_ph_jet_outflow)
        except Exception as e:
            logger.info(f"An error occurred: {e}")
            logger.info(f"R_ph is reached at a time later than integration range (~200 days)")
    
        R_bo_jet_outflow = None
        t_bo_jet_outflow = None
        R_bo_jet_outflow_equation = tau_m_jet_outflow_results - ct.c/v_s_result
        R_bo_jet_outflow_equation_interp = interp1d(R_bo_jet_outflow_equation, t_jet_outflow_result, kind='linear')
        try:
            t_bo_jet_outflow = R_bo_jet_outflow_equation_interp(0)
            R_bo_jet_outflow = R_s_result_interp(t_bo_jet_outflow)
            logger.info(f"Breakout time: {t_bo_jet_outflow/60/60/24}")
        except Exception as e:
            logger.info(f"An error occurred: {e}")
            logger.info(f"Breakout occurs at time grater than 500 days")
            continue
    
        if R_bo_jet_outflow is not None:
            t_duration_jet_outflow = emission_dur_func(rho_mp, H, R_ph_jet_outflow, R_bo_jet_outflow)
            logger.info(f"Duration of emission: {t_duration_jet_outflow/60/60/24}")
            v_s_result_interp = interp1d(t_jet_outflow_result, v_s_result, kind='linear')
            v_s_bo_jet_outflow = v_s_result_interp(t_bo_jet_outflow)
            rho_disk_bo_jet_outflow = rho_disk_func(rho_mp, R_bo_jet_outflow, H)
            L_th_w_bo_jet_outflow = L_th_w_func(R_bo_jet_outflow, rho_disk_bo_jet_outflow, v_s_bo_jet_outflow)
            T_jet_outflow_bo = T_jet_head_bo_func(t_bo_jet_outflow, rho_disk_bo_jet_outflow, v_s_bo_jet_outflow/ct.c)
            #nu_vals = np.logspace(5, 21, 1000000)
            #sed_bb_jet_outflow_bo = sed_bb(nu_vals, T_jet_outflow_bo, L_th_w_bo_jet_outflow)
            if t_ph_jet_outflow is None:
                t_ph_jet_outflow = np.nan
            jet_outflow_props[key][f'{id_val}'] = [t_ph_jet_outflow, t_bo_jet_outflow, t_duration_jet_outflow, T_jet_outflow_bo, L_th_w_bo_jet_outflow]
        else: 
            logger.info(f"Duration of signal cannot be calculated as breakout has occured too late")
            ###Calculating Luminosity Spectra:
            ###Jet Outflow
            logger.info(f"Not possible to calculate emission properties for these parameter values")



with h5py.File("jet_outflow_properties_SMBH_bins_kmeans1.h5", "w") as hf:
    jet_outflow_group = hf.create_group("jet_outflow_props")
    for agn_key in jet_outflow_props.keys():
        agn_group = jet_outflow_group.create_group(str(agn_key))
        for merger_id in jet_outflow_props[agn_key].keys():
            props = jet_outflow_props[agn_key][merger_id]
            data = np.array([props[0], props[1], props[2], props[3][0], props[3][1], props[4]])
            agn_group.create_dataset(str(merger_id), data=data)
