import numpy as np
import xarray as xr
import numpy.linalg as LA
from dateutil.relativedelta import relativedelta
import calendar
import datetime as dt
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta


class LIM(object):
    """
        class LIM object
    """
    #---------------------------------
    def __init__(self, tunit="month", ac_order=1,tau=1,nave=1):
        """
        initialize the LIM
            tau    : Tau
        """
        self.tunit=tunit
        self.ac_order = ac_order
        self.tau = tau
        self.nave = nave
    def fit_LIM(self, X, var_names=None, time=None):
        XN = _convert_to_numpy(X)        
        C_0_array,C_tau_array=_get_covmatrix(XN,self.tau,ac_order=self.ac_order,nave=self.nave)
        # Get LIM operator
        B_real,B_imag,Q_real,Q_imag=_get_LIMoper_from_covmatrix(C_0_array,C_tau_array,self.tau)
        ndim=np.shape(B_real)
        ac_order=ndim[0];rank_x =ndim[1]
        axis_rankx = np.arange(1, rank_x + 1, dtype=np.int32)
        axis_ranky = np.arange(1, rank_x + 1, dtype=np.int32)
        cycle = np.arange(1, ac_order+ 1, dtype=np.int32)
        xr_Br = xr.DataArray(B_real, dims={ 'cycle': cycle,'ranky': axis_ranky, 'rankx': axis_rankx},
                              coords={'ranky': axis_ranky, 'rankx': axis_rankx, 'cycle': cycle})
        xr_Bi = xr.DataArray(B_imag,  dims={ 'cycle': cycle,'ranky': axis_ranky, 'rankx': axis_rankx},
                              coords={'ranky': axis_ranky, 'rankx': axis_rankx, 'cycle': cycle})
        xr_Qr = xr.DataArray(Q_real,  dims={ 'cycle': cycle,'ranky': axis_ranky, 'rankx': axis_rankx},
                              coords={'ranky': axis_ranky, 'rankx': axis_rankx, 'cycle': cycle})
        xr_Qi = xr.DataArray(Q_imag,  dims={ 'cycle': cycle,'ranky': axis_ranky, 'rankx': axis_rankx},
                              coords={'ranky': axis_ranky, 'rankx': axis_rankx, 'cycle': cycle})
        xr_C0 = xr.DataArray(np.real(C_0_array),  dims={ 'cycle': cycle,'ranky': axis_ranky, 'rankx': axis_rankx},
                              coords={'ranky': axis_ranky, 'rankx': axis_rankx, 'cycle': cycle})
        xr_Ctau = xr.DataArray(np.real(C_tau_array),  dims={ 'cycle': cycle,'ranky': axis_ranky, 'rankx': axis_rankx},
                              coords={'ranky': axis_ranky, 'rankx': axis_rankx, 'cycle': cycle})
        ds_out = xr.Dataset({'B_real': xr_Br,
                             'B_imag': xr_Bi,
                             'Q_real': xr_Qr,
                             'Q_imag': xr_Qi,
                             'C0': xr_C0,
                             'Ctau': xr_Ctau,
                             })
        ds_out.attrs['tau'] = self.tau
        return(ds_out)
    def _get_var_names(self, X, var_names=None):
        X_np = _convert_to_numpy(X)
        n_var = X_np.shape[0]
        axis_rank = np.arange(1, n_var + 1, dtype=np.int32)
        if var_names:
            if len(var_names) != n_var:
                raise ValueError(f'Input var_names must have the same dimension with Input X!')
            # add prefix "X" to numeric var_names and convert to string
            var_names = ['X' + str(name) if isinstance(name, (int, float)) else str(name) for name in var_names]
            ds_names = xr.DataArray(var_names, dims=['ranky'], coords={'ranky': axis_rank})
        elif isinstance(X, xr.Dataset):
            ds_names = xr.DataArray(list(X.data_vars), dims=['ranky'], coords={'ranky': axis_rank})
        else:
            ds_names = xr.DataArray([f"X{i}" for i in axis_rank], dims=['ranky'], coords={'ranky': axis_rank})
        return xr.Dataset({'var_names': ds_names})
    def integ_LIM_stochastic_forward(self,fit_ds,ini_ds,start_dt,end_dt,tdelta,\
        store_int,store_unit="month",\
            rmnoise=False,runlog=False):
        var_names = list(ini_ds.data_vars)
        if (rmnoise==True):
            noise_factor=0.0
        else:
            noise_factor=1.0
        # Set time stepping
        nstep,time_store,time_ave=set_integtime(start_dt,end_dt,tdelta,self.tunit,store_int,store_unit)
        nstep_store=len(time_store)

        # Read matrix
        B_real_in=np.copy(fit_ds.B_real);B_imag_in=np.copy(fit_ds.B_imag)
        Q_real_in=np.copy(fit_ds.Q_real);Q_imag_in=np.copy(fit_ds.Q_imag)
        nmode,ac_order,B,Q_evects_array,Q_evals_array=set_matrix(B_real_in,B_imag_in,Q_real_in,Q_imag_in)
        
        # Read initial conditions
        X0 = ini_ds.to_array().to_numpy()
        X=np.copy(X0)
        X_store=np.zeros((nmode,nstep_store))
        avg_X=np.copy(X0);istep_store=1;istore=0
        # Start integration       
        for it in range(1,nstep+1):
            itime=it*tdelta
            dt_now=get_datetime(start_dt,itime,self.tunit)
            imonth_f=int(itime)%ac_order
            B_tmp=B[imonth_f,:,:]
            deterministic=np.dot(B_tmp, X) * tdelta
            random = np.random.normal(size=(nmode))
            stochastic= np.dot(Q_evects_array[imonth_f,:,:],(np.sqrt(Q_evals_array[imonth_f,:]*tdelta)*random))
            # Integrate the LIM using the Heun method
            update_1=deterministic+stochastic*noise_factor
            X_tmp=X+update_1
            deterministic=np.dot(B_tmp,X_tmp) * tdelta
            update_2=deterministic+stochastic*noise_factor
            X_tmp=X+0.5*(update_1+update_2)
            X=X_tmp                    
            if (dt_now>=time_store[istore]):
                if (runlog==True):
                    print("Output=",dt_now,"at",istore,time_store[istore])
                avg_X=avg_X/istep_store
                X_store[:,istore]=np.copy(avg_X)
                istore=istore+1
                avg_X[:]=avg_X*0;istep_store=0
                if (istore>=nstep_store):
                    break
            else:
                istep_store=istep_store+1
                avg_X=avg_X+X
        coords = {'ranky': fit_ds.ranky, 'time': time_ave}
        X_ds = xr.DataArray(X_store, dims=['ranky', 'time'], coords=coords)
        out_ds = variable_model_to_xarray(X_ds, var_names)
        return(out_ds)
    def integ_LIM_stochastic_nudge(self,fit_ds,ini_ds,nudge_ds,weight_ds,start_dt,end_dt,tdelta,\
        store_int,store_unit="month",\
            rmnoise=False,runlog=False):
        var_names = list(ini_ds.data_vars)
        if (rmnoise==True):
            noise_factor=0.0
        else:
            noise_factor=1.0
        # Set time stepping
        nstep,time_store,time_ave=set_integtime(start_dt,end_dt,tdelta,self.tunit,store_int,store_unit)
        nstep_store=len(time_store)

        # Read matrix
        B_real_in=np.copy(fit_ds.B_real);B_imag_in=np.copy(fit_ds.B_imag)
        Q_real_in=np.copy(fit_ds.Q_real);Q_imag_in=np.copy(fit_ds.Q_imag)
        nmode,ac_order,B,Q_evects_array,Q_evals_array=set_matrix(B_real_in,B_imag_in,Q_real_in,Q_imag_in)
        
        # Read initial conditions
        #X_nudge = nudge_ds.to_array().to_numpy()
        weight = weight_ds.to_array().to_numpy()
        weight=weight[0,:,:]
        X0 = ini_ds.to_array().to_numpy()
        X=np.copy(X0)
        X_store=np.zeros((nmode,nstep_store))
        avg_X=np.copy(X0);istep_store=1;istore=0
        # Start integration    
        imonth_n=-1
        for it in range(1,nstep+1):
            itime=it*tdelta
            dt_now=get_datetime(start_dt,itime,self.tunit)
            imonth_f=int(itime)%ac_order
            B_tmp=B[imonth_f,:,:]
            if (imonth_n!=imonth_f):
                X_nudge_x = nudge_ds.interp(time=dt_now)
                imonth_n=imonth_f
            X_nudge=X_nudge_x.to_array().to_numpy()

            deterministic=np.dot(B_tmp, X) * tdelta
            nudge_term=np.dot(weight,(X_nudge-X))*tdelta
            random = np.random.normal(size=(nmode))
            stochastic= np.dot(Q_evects_array[imonth_f,:,:],(np.sqrt(Q_evals_array[imonth_f,:]*tdelta)*random))
            # Integrate the LIM using the Heun method
            update_1=deterministic+nudge_term+stochastic*noise_factor
            X_tmp=X+update_1
            deterministic=np.dot(B_tmp,X_tmp) * tdelta
            nudge_term=np.dot(weight,(X_nudge-X_tmp))*tdelta
            update_2=deterministic+nudge_term+stochastic*noise_factor

            X_tmp=X+0.5*(update_1+update_2)
            X=X_tmp                    

            if (dt_now>=time_store[istore]):
                if (runlog==True):
                    print("Output=",dt_now,"at",istore,time_store[istore])
                avg_X=avg_X/istep_store
                X_store[:,istore]=np.copy(avg_X)
                istore=istore+1
                avg_X[:]=avg_X*0;istep_store=0
                if (istore>=nstep_store):
                    break
            else:
                istep_store=istep_store+1
                avg_X=avg_X+X
        coords = {'ranky': fit_ds.ranky, 'time': time_ave}
        X_ds = xr.DataArray(X_store, dims=['ranky', 'time'], coords=coords)
        out_ds = variable_model_to_xarray(X_ds, var_names)
        return(out_ds)



def _convert_to_numpy(data):
    """
    Convert the given data (either xr.Dataset, xr.DataArray, or numpy array) to numpy format.
    """
    # Convert xr.Dataset to a numpy array.
    if isinstance(data, xr.Dataset):
        return data.to_array().to_numpy()

    # Convert xr.DataArray to a numpy array. If it's 1-dimensional, reshape it.
    elif isinstance(data, xr.DataArray):
        data_np = data.to_numpy()
        return data_np[np.newaxis, :] if len(data.shape) == 1 else data_np

    # If data is already a numpy array and it's 1-dimensional, reshape it.
    else:
        return data[np.newaxis, :] if len(data.shape) == 1 else data

def _cal_covariance(data1,data2):
    ndim=np.shape(data1)
    ntime=ndim[1]
    data1 = data1 - np.mean(data1, axis=1, keepdims=True)
    data2 = data2 - np.mean(data2, axis=1, keepdims=True)
    C_0=np.dot(data1,np.transpose(data1))/ntime
    C_tau=np.dot(data2,np.transpose(data1))/ntime
    return(C_0,C_tau)
def _get_covmatrix(pcs,tau,ac_order=1,nave=1):
    ndim=np.shape(pcs)
    nmode=ndim[0];ntime=ndim[1]
    C_0_array=np.zeros((ac_order,nave,nmode,nmode))
    C_tau_array=np.zeros((ac_order,nave,nmode,nmode))
    hnave=int((nave-1)/2)
    for im in range(0,ac_order):
        for i in range(0,nave):
            ilag=-hnave+i
            im_target=(im+ilag)%ac_order
            data1=np.copy(pcs[:,im_target:(ntime-1-tau):ac_order])
            data2=np.copy(pcs[:,im_target+tau:(ntime-1):ac_order])
            C_0_array[im,i,:,:],C_tau_array[im,i,:,:]=_cal_covariance(data1,data2)
    C_0_array=np.nanmean(C_0_array,axis=1)
    C_tau_array=np.nanmean(C_tau_array,axis=1)
    return(C_0_array,C_tau_array)
def _get_LIMoper_from_covmatrix(C_0,C_tau,tau,nstep_data=1.0):
    """nstep_data : Number of time steps per data"""
    tau_days=tau*nstep_data
    ndim=np.shape(C_0)
    ac_order=ndim[0];nmode=ndim[1]
    time_out=np.zeros((ac_order))
    B_real=np.zeros((ac_order,nmode,nmode)); B_imag=np.zeros((ac_order,nmode,nmode))
    Q_real=np.zeros((ac_order,nmode,nmode)); Q_imag=np.zeros((ac_order,nmode,nmode))
    for im in range(0,ac_order):
        Gt=np.dot(C_tau[im,:,:],LA.inv(C_0[im,:,:]))
        Gtw,Gtv = LA.eig(Gt)
        Lt=(1.0/tau_days)*np.log(Gtw)
        Gtinv=LA.inv(Gtv)
        # Operator
        B=np.dot(np.dot(Gtv,np.diag(Lt)),Gtinv)
        B_real[im,:,:]=np.real(B);B_imag[im,:,:]=np.imag(B)
    # Q
    for im in range(0,ac_order):
        if (im == ac_order-1):
            im_next=0
        else:
            im_next=im+1
        if (im == 0):
            im_bef=ac_order-1
        else:
            im_bef=im-1
        B=B_real[im,:,:]+B_imag[im,:,:]*1j
        Q=0.5*(C_0[im_next,:,:]-C_0[im_bef,:,:])-np.dot(B,C_0[im,:,:])-np.dot(C_0[im,:,:],np.conjugate(np.transpose(B)))
        Q_real[im,:,:]=np.real(Q);Q_imag[im,:,:]=np.imag(Q)
    return(B_real,B_imag,Q_real,Q_imag)


def set_integtime(dt1,dt2,tdelta,tdelta_unit,store_int,store_unit="month",ref_dt=dt.datetime(1900,1,1,0,0,0)):
    if (tdelta_unit=="year"):
        diff = relativedelta(dt2, dt1)
        total_years = diff.years
        fraction_months = diff.months / 12
        remaining_days = (dt2 - (dt1 + relativedelta(years=total_years, months=diff.months))).days
        days_in_month = calendar.monthrange(dt2.year, dt2.month)[1]
        fraction_days = (remaining_days / days_in_month) / 12
        ntotal = total_years + fraction_months + fraction_days
    elif (tdelta_unit=="month"):
        diff = relativedelta(dt2, dt1)
        total_months = diff.years * 12 + diff.months
        remaining_days = (dt2 - (dt1 + relativedelta(months=total_months))).days
        days_in_month = calendar.monthrange(dt2.year, dt2.month)[1]
        ntotal = total_months + remaining_days / days_in_month
    elif (tdelta_unit=="day"):
        delta = dt2 - dt1
        # 整数日数
        total_days = delta.days
        ntotal = total_days + delta.seconds / (24 * 60 * 60)
    nstep=int(ntotal/tdelta)+1
    if (store_unit=='year'):
        nstore_int=(dt2.year-dt1.year)
    elif (store_unit=='month'):
        nstore_int=(dt2.year-dt1.year)*12+(dt2.month-dt1.month)
    elif (store_unit=='day'):
        nstore_int=(dt2-dt1).days
    ref_units='days since '+str(ref_dt)
    time_store=[]
    time_ave=[]
    for it in range(0,nstore_int):
        if (store_unit=='year'):
            tmp=dt1+relativedelta(years=((it+1)*store_int))
            time_store.append(tmp)
            tmp1=tmp-relativedelta(years=(store_int))
            ndays=(tmp-tmp1).days
            tmp1=tmp1+relativedelta(days=ndays*0.5)
            time_ave.append(tmp1)
        elif (store_unit=='month'):
            tmp=dt1+relativedelta(months=((it+1)*store_int))
            time_store.append(tmp)
            tmp1=tmp-relativedelta(months=(store_int))
            ndays=(tmp-tmp1).days
            tmp1=tmp1+relativedelta(days=ndays*0.5)
            time_ave.append(tmp1)
        elif (store_unit=='day'):
            tmp=dt1+relativedelta(days=((it+1)*store_int))
            time_store.append(tmp)
            tmp1=tmp-relativedelta(days=(store_int))
            ndays=(tmp-tmp1).days
            tmp1=tmp1+relativedelta(days=ndays*0.5)
            time_ave.append(tmp1)
    time_store=np.asarray(time_store)
    time_ave=np.asarray(time_ave)
    return(nstep,time_store,time_ave)



def get_datetime(dt1, ntime, tunit):
    """
    Calculate the new datetime by adding fractional days, months, or years to a starting datetime.

    Args:
        dt1 (datetime): The starting datetime.
        ntime (float): The time to add (can include fractional values).
        tunit (str): The unit of time ("day", "month", or "year").

    Returns:
        datetime: The new datetime after adding the specified time.

    Example:
        dt1 = datetime(2020, 1, 15)

        # Add fractional days
        print(get_datetime(dt1, 2.5, "day"))
        # Output: 2020-01-17 12:00:00

        # Add fractional months
        print(get_datetime(dt1, 1.75, "month"))
        # Output: 2020-03-01 18:00:00

        # Add fractional years
        print(get_datetime(dt1, 1.5, "year"))
        # Output: 2021-07-15 12:00:00
    """
    if tunit == "day":
        # Add fractional days
        new_date = dt1 + timedelta(days=ntime)
    elif tunit == "month":
        # Separate the integer and fractional parts of months
        whole_months = int(ntime)
        fractional_months = ntime - whole_months

        # Add the integer part of months
        new_date = dt1 + relativedelta(months=whole_months)

        # Convert the fractional part of months to days and add
        days_in_month = (new_date + relativedelta(months=1) - new_date).days
        new_date += timedelta(days=fractional_months * days_in_month)
    elif tunit == "year":
        # Separate the integer and fractional parts of years
        whole_years = int(ntime)
        fractional_years = ntime - whole_years

        # Add the integer part of years
        new_date = dt1 + relativedelta(years=whole_years)

        # Convert the fractional part of years to months
        fractional_months = fractional_years * 12
        whole_months = int(fractional_months)
        remaining_fraction = fractional_months - whole_months

        # Add the integer part of months
        new_date += relativedelta(months=whole_months)

        # Convert the remaining fractional part of months to days and add
        days_in_month = (new_date + relativedelta(months=1) - new_date).days
        new_date += timedelta(days=remaining_fraction * days_in_month)
    else:
        raise ValueError("tunit must be 'day', 'month', or 'year'.")

    return new_date

def set_matrix(B_real,B_imag,Q_real,Q_imag):
    ndim=np.shape(B_real)
    nmode=ndim[1]
    mode=np.linspace(1.00,1.0*nmode,nmode)
    B=B_real+B_imag*1j
    ndim=np.shape(B)
    Q=Q_real+Q_imag*1j
    ndim_q=np.shape(Q);
    if (len(ndim_q)>2):
        ac_order=ndim_q[0]
    else:
        ac_order=1
        Q=np.reshape(Q,(1,nmode,nmode))
        B=np.reshape(B,(1,nmode,nmode))
    Q_evects_array=np.zeros((ac_order,nmode,nmode))
    Q_evals_array=np.zeros((ac_order,nmode))

    for im in range(0,ac_order):
        q_evals,q_evects=LA.eigh(Q[im,:,:])
        sort_idx = q_evals.argsort()
        q_evals = q_evals[sort_idx][::-1]
        q_evects = q_evects[:, sort_idx][:, ::-1]
        num_neg = (q_evals < 0).sum()

        #Correct q
        if num_neg > 0:
            pos_q_evals = q_evals[q_evals > 0]
            scale_factor = q_evals.sum() / pos_q_evals.sum()
            q_evals = q_evals[:-num_neg]*scale_factor
            q_evects = q_evects[:, :-num_neg]
        q_evects = np.array(q_evects)
        num_evals = q_evals.shape[0]
        Q_evects_array[im,:,0:num_evals]=q_evects
        Q_evals_array[im,0:num_evals]=q_evals
    return(nmode,ac_order,B,Q_evects_array,Q_evals_array)
def variable_xarray_to_model(xr_ds, ncycle=12):
    """
        xr.Dataset to the model X with [nrank, ntime]
    """
    X = xr_ds.to_array().to_numpy()
    rank_y = X.shape[0]
    ntim = X.shape[1]
    axis_ranky = np.arange(1, rank_y+1, step=1, dtype=np.int32)
    print(np.shape(axis_ranky),"sa")
    tim = np.arange(1./ncycle/2., ntim/ncycle,
                    step=1./ncycle, dtype=np.float32)
    return xr.DataArray(X, dims={'ranky': axis_ranky, 'time': tim}, coords={'ranky': axis_ranky, 'time': tim})


def variable_model_to_xarray(model_X, var_names):
    """
        model variable to individual components
    """
    for k, var in enumerate(var_names):
        tmp_var = model_X.sel(ranky=k+1).drop('ranky')
        if k == 0:
            model_ds = xr.Dataset({var: tmp_var})
        else:
            model_ds[var] = tmp_var
    return model_ds
