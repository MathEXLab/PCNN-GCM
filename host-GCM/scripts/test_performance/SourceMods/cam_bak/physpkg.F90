module physpkg
  !-----------------------------------------------------------------------
  ! Purpose:
  !
  ! Provides the interface to CAM physics package
  !
  ! Revision history:
  ! Aug  2005,  E. B. Kluzek,  Creation of module from physpkg subroutine
  ! 2005-10-17  B. Eaton       Add contents of inti.F90 to phys_init().  Add
  !                            initialization of grid info in phys_state.
  ! Nov 2010    A. Gettelman   Put micro/macro physics into separate routines
  !-----------------------------------------------------------------------

  use shr_kind_mod,     only: r8 => shr_kind_r8
  use spmd_utils,       only: masterproc
  use physics_types,    only: physics_state, physics_tend, physics_state_set_grid, &
       physics_ptend, physics_tend_init, physics_update,    &
       physics_ptend_init, physics_type_alloc
  use phys_grid,        only: get_ncols_p
  use phys_gmean,       only: gmean_mass
  use ppgrid,           only: begchunk, endchunk, pcols, pver, pverp
  use constituents,     only: pcnst, cnst_name, cnst_get_ind
  use camsrfexch,       only: cam_out_t, cam_in_t

  use cam_control_mod,  only: ideal_phys, adiabatic
  use phys_control,     only: phys_do_flux_avg, waccmx_is
  use scamMod,          only: single_column, scm_crm_mode
  use flux_avg,         only: flux_avg_init
  use cldwat,           only: inimc
#ifdef SPMD
  use mpishorthand
  use spmd_utils,       only: iam
#endif
  use perf_mod
  use cam_logfile,     only: iulog
  use camsrfexch,      only: cam_export  ! spcam_root/models/atm/cam/src/control/camsrfexch.F90

  use cam_history,    only: outfld

  implicit none
  ! include 'mpif.h'     ! mpi support     
  private

  !  Physics buffer index
  integer ::  teout_idx          = 0  

  integer ::  tini_idx           = 0 
  integer ::  qini_idx           = 0 
  integer ::  cldliqini_idx      = 0 
  integer ::  cldiceini_idx      = 0 

  integer ::  prec_str_idx       = 0
  integer ::  snow_str_idx       = 0
  integer ::  prec_sed_idx       = 0
  integer ::  snow_sed_idx       = 0
  integer ::  prec_pcw_idx       = 0
  integer ::  snow_pcw_idx       = 0
  integer ::  prec_dp_idx        = 0
  integer ::  snow_dp_idx        = 0
  integer ::  prec_sh_idx        = 0
  integer ::  snow_sh_idx        = 0
  !++ Han Yilun
  integer ier               ! return mpi error status
  logical :: use_NN_couple = .True. !changed by Han Yilun 2021-02-07

  save

  ! Public methods
  public phys_register ! was initindx  - register physics methods
  public phys_init   ! Public initialization method
  public phys_run1   ! First phase of the public run method
  public phys_run2   ! Second phase of the public run method
  public phys_final  ! Public finalization method
  !
  ! Private module data
  !

  !======================================================================= 
contains


subroutine phys_register
    !----------------------------------------------------------------------- 
    ! 
    ! Purpose: Register constituents and physics buffer fields.
    ! 
    ! Author:    CSM Contact: M. Vertenstein, Aug. 1997
    !            B.A. Boville, Oct 2001
    !            A. Gettelman, Nov 2010 - put micro/macro physics into separate routines
    ! 
    !-----------------------------------------------------------------------
    use physics_buffer, only: pbuf_init_time
    use shr_kind_mod,       only: r8 => shr_kind_r8
    use spmd_utils,         only: masterproc
    use constituents,       only: pcnst, cnst_add, cnst_chk_dim, cnst_name

    use cam_control_mod,    only: moist_physics
    use phys_control,       only: phys_do_flux_avg, phys_getopts, waccmx_is
    use chemistry,          only: chem_register
    use cloud_fraction,     only: cldfrc_register
    use stratiform,         only: stratiform_register
    use microp_driver,      only: microp_driver_register
    use macrop_driver,      only: macrop_driver_register
    use clubb_intr,         only: clubb_register_cam
    use conv_water,         only: conv_water_register
    use physconst,          only: mwdry, cpair, mwh2o, cpwv
    use tracers,            only: tracers_register
    use check_energy,       only: check_energy_register
    use aerosol_intr,       only: aerosol_register_cnst
    use carma_intr,         only: carma_register
    use cam3_aero_data,     only: cam3_aero_data_on, cam3_aero_data_register
    use cam3_ozone_data,    only: cam3_ozone_data_on, cam3_ozone_data_register
    use ghg_data,           only: ghg_data_register
    use vertical_diffusion, only: vd_register
    use convect_deep,       only: convect_deep_register
    use convect_shallow,    only: convect_shallow_register
    use radiation,          only: radiation_register
    use co2_cycle,          only: co2_register
    use flux_avg,           only: flux_avg_register
#if ( defined WACCM_PHYS )
    use exbdrift,           only: exbdrift_register
    use gw_drag,            only: gw_drag_register
#endif
    use iondrag,            only: iondrag_register
    use ionosphere,         only: ionos_register
    use string_utils,       only: to_lower
    use prescribed_ozone,   only: prescribed_ozone_register
    use prescribed_volcaero,only: prescribed_volcaero_register
    use prescribed_aero,    only: prescribed_aero_register
    use prescribed_ghg,     only: prescribed_ghg_register
    use sslt_rebin,         only: sslt_rebin_register
    use aoa_tracers,        only: aoa_tracers_register
    use aircraft_emit,      only: aircraft_emit_register
    use cam_diagnostics,    only: diag_register
    use cloud_diagnostics,  only: cloud_diagnostics_register
    use physics_buffer,     only: pbuf_add_field, dtype_r8
    use crm_physics,        only: crm_physics_register

    implicit none
    !---------------------------Local variables-----------------------------
    !
    integer  :: m        ! loop index
    integer  :: mm       ! constituent index 
    !-----------------------------------------------------------------------

    character(len=16) :: microp_scheme
    logical           :: do_clubb_sgs
    logical           :: use_SPCAM
    character(len=16) :: SPCAM_microp_scheme

    call phys_getopts( microp_scheme_out = microp_scheme )
    call phys_getopts( do_clubb_sgs_out  = do_clubb_sgs )
    call phys_getopts( use_SPCAM_out = use_SPCAM )
    call phys_getopts( SPCAM_microp_scheme_out = SPCAM_microp_scheme)
    
    ! Initialize pbuf_times
    call pbuf_init_time()

    ! Register water vapor.
    ! ***** N.B. ***** This must be the first call to cnst_add so that
    !                  water vapor is constituent 1.
    if (moist_physics) then
       call cnst_add('Q', mwh2o, cpwv, 1.E-12_r8, mm, &
            longname='Specific humidity', readiv=.true., is_convtran1=.true.)
    else
       call cnst_add('Q', mwh2o, cpwv, 0.0_r8, mm, &
            longname='Specific humidity', readiv=.false., is_convtran1=.true.)
    end if

    ! Fields for physics package diagnostics
    call pbuf_add_field('TINI',      'physpkg', dtype_r8, (/pcols,pver/), tini_idx)
    call pbuf_add_field('QINI',      'physpkg', dtype_r8, (/pcols,pver/), qini_idx)
    call pbuf_add_field('CLDLIQINI', 'physpkg', dtype_r8, (/pcols,pver/), cldliqini_idx)
    call pbuf_add_field('CLDICEINI', 'physpkg', dtype_r8, (/pcols,pver/), cldiceini_idx)

    ! check energy package
    call check_energy_register

    ! If using an ideal/adiabatic physics option, the CAM physics parameterizations 
    ! aren't called.
    if (moist_physics) then

       ! register fluxes for saving across time
       if (phys_do_flux_avg()) call flux_avg_register()

       call cldfrc_register()

       ! cloud water
       if( microp_scheme .eq. 'RK' ) then
          call stratiform_register()
       elseif( microp_scheme .eq. 'MG' ) then
          if (.not. do_clubb_sgs) call macrop_driver_register()
          call microp_driver_register()
       end if
       
       ! Register CLUBB_SGS here
       if (do_clubb_sgs) call clubb_register_cam()
       

       call pbuf_add_field('PREC_STR',  'physpkg',dtype_r8,(/pcols/),prec_str_idx)
       call pbuf_add_field('SNOW_STR',  'physpkg',dtype_r8,(/pcols/),snow_str_idx)
       call pbuf_add_field('PREC_PCW',  'physpkg',dtype_r8,(/pcols/),prec_pcw_idx)
       call pbuf_add_field('SNOW_PCW',  'physpkg',dtype_r8,(/pcols/),snow_pcw_idx)
       call pbuf_add_field('PREC_SED',  'physpkg',dtype_r8,(/pcols/),prec_sed_idx)
       call pbuf_add_field('SNOW_SED',  'physpkg',dtype_r8,(/pcols/),snow_sed_idx)

       call conv_water_register()

       ! chemical constituents
       call chem_register()

       ! co2 constituents
       call co2_register()

       ! register data model ozone with pbuf
       if (cam3_ozone_data_on) then
          call cam3_ozone_data_register()
       end if
       call prescribed_volcaero_register()
       call prescribed_ozone_register()
       call prescribed_aero_register()
       call prescribed_ghg_register()
       call sslt_rebin_register

       ! CAM3 prescribed aerosols
       if (cam3_aero_data_on) then
          call cam3_aero_data_register()
       end if

       ! register various data model gasses with pbuf
       call ghg_data_register()

#if ( defined WACCM_PHYS )
       ! Initialize e and b fields
       call exbdrift_register()
       ! waccm gravity wave drag
       call gw_drag_register()
#endif

       ! carma microphysics
       ! 
       ! NOTE: Needs to come before aerosol_register_cnst, so that the CARMA
       ! flags are defined by then.
       call carma_register()

       if ( waccmx_is('ionosphere') .or. waccmx_is('neutral') ) then
          ! Register iondrag variables with pbuf
          call iondrag_register()
          ! Register ionosphere variables with pbuf if mode set to ionosphere
          if( waccmx_is('ionosphere') ) then
             call ionos_register()
          endif
       endif

       ! aerosols
       call aerosol_register_cnst()

       call aircraft_emit_register()

       ! deep convection
       call convect_deep_register

       !  shallow convection
       call convect_shallow_register


       if (use_SPCAM) call crm_physics_register

       ! radiation
       call radiation_register
       call cloud_diagnostics_register

       ! vertical diffusion
       if (.not. do_clubb_sgs) call vd_register()
    end if

    ! Register diagnostics PBUF
    call diag_register()

    ! Register age of air tracers
    call aoa_tracers_register()

    ! Register test tracers
    ! ***** N.B. ***** This is the last call to register constituents because
    !                  the test tracers fill the remaining available slots up
    !                  to constituent number PCNST -- regardless of what PCNST is set to.
    call tracers_register()

    ! All tracers registered, check that the dimensions are correct
    call cnst_chk_dim()

    ! ***NOTE*** No registering constituents after the call to cnst_chk_dim.

end subroutine phys_register



  !======================================================================= 

subroutine phys_inidat( cam_out, pbuf2d )
    use abortutils, only : endrun

    use physics_buffer, only : pbuf_get_index, pbuf_get_field, physics_buffer_desc, pbuf_set_field, pbuf_times


    use cam_initfiles,       only: initial_file_get_id, topo_file_get_id
    use pio,                 only: file_desc_t
    use ncdio_atm,           only: infld
    use dycore,              only: dycore_is
    use polar_avg,           only: polar_average
    use short_lived_species, only: initialize_short_lived_species
    use infnan,              only: inf
    use comsrf,              only: landm, sgh, sgh30
    use cam_control_mod,     only: aqua_planet

    type(cam_out_t),     intent(inout) :: cam_out(begchunk:endchunk)
    type(physics_buffer_desc), pointer :: pbuf2d(:,:)
    integer :: lchnk, m, n, i, k, ncol
    type(file_desc_t), pointer :: fh_ini, fh_topo
    character(len=8) :: fieldname
    real(r8), pointer :: cldptr(:,:,:,:), convptr_3d(:,:,:,:)
    real(r8), pointer :: tptr(:,:), tptr3d(:,:,:), tptr3d_2(:,:,:)
    real(r8), pointer :: qpert(:,:)

    character*11 :: subname='phys_inidat' ! subroutine name
    integer :: tpert_idx, qpert_idx, pblh_idx

    logical :: found=.false., found2=.false.
    integer :: ierr
    character(len=4) :: dim1name
    integer :: ixcldice, ixcldliq
    nullify(tptr,tptr3d,tptr3d_2,cldptr,convptr_3d)

    fh_ini=>initial_file_get_id()

    !   dynamics variables are handled in dyn_init - here we read variables needed for physics 
    !   but not dynamics

    if(dycore_is('UNSTRUCTURED')) then  
       dim1name='ncol'
    else
       dim1name='lon'
    end if
    if(aqua_planet) then
       sgh = 0._r8
       sgh30 = 0._r8
       landm = 0._r8
    else
       fh_topo=>topo_file_get_id()
       call infld('SGH', fh_topo, dim1name, 'lat', 1, pcols, begchunk, endchunk, &
            sgh, found, grid_map='PHYS')
       if(.not. found) call endrun('ERROR: SGH not found on topo file')

       call infld('SGH30', fh_topo, dim1name, 'lat', 1, pcols, begchunk, endchunk, &
            sgh30, found, grid_map='PHYS')
       if(.not. found) then
          if (masterproc) write(iulog,*) 'Warning: Error reading SGH30 from topo file.'
          if (masterproc) write(iulog,*) 'The field SGH30 will be filled using data from SGH.'
          sgh30 = sgh
       end if

       call infld('LANDM_COSLAT', fh_topo, dim1name, 'lat', 1, pcols, begchunk, endchunk, &
            landm, found, grid_map='PHYS')

       if(.not.found) call endrun(' ERROR: LANDM_COSLAT not found on topo dataset.')
    end if

    allocate(tptr(1:pcols,begchunk:endchunk))

    call infld('PBLH', fh_ini, dim1name, 'lat', 1, pcols, begchunk, endchunk, &
         tptr(:,:), found, grid_map='PHYS')
    if(.not. found) then
       tptr(:,:) = 0._r8
       if (masterproc) write(iulog,*) 'PBLH initialized to 0.'
    end if
    pblh_idx = pbuf_get_index('pblh')

    call pbuf_set_field(pbuf2d, pblh_idx, tptr)

    call infld('TPERT', fh_ini, dim1name, 'lat', 1, pcols, begchunk, endchunk, &
         tptr(:,:), found, grid_map='PHYS')
    if(.not. found) then
       tptr(:,:) = 0._r8
       if (masterproc) write(iulog,*) 'TPERT initialized to 0.'
    end if
    tpert_idx = pbuf_get_index( 'tpert')
    call pbuf_set_field(pbuf2d, tpert_idx, tptr)

    fieldname='QPERT'  
    qpert_idx = pbuf_get_index( 'qpert',ierr)
    if (qpert_idx > 0) then
       call infld(fieldname, fh_ini, dim1name, 'lat', 1, pcols, begchunk, endchunk, &
            tptr, found, grid_map='PHYS')
       if(.not. found) then
          tptr=0_r8
          if (masterproc) write(iulog,*) trim(fieldname), ' initialized to 0.'
       end if

       allocate(tptr3d_2(pcols,pcnst,begchunk:endchunk))
       tptr3d_2 = 0_r8
       tptr3d_2(:,1,:) = tptr(:,:)

       call pbuf_set_field(pbuf2d, qpert_idx, tptr3d_2)
       deallocate(tptr3d_2)
    end if

    fieldname='CUSH'
    m = pbuf_get_index('cush')
    call infld(fieldname, fh_ini, dim1name, 'lat', 1, pcols, begchunk, endchunk, &
         tptr, found, grid_map='PHYS')
    if(.not.found) then
       if(masterproc) write(iulog,*) trim(fieldname), ' initialized to 1000.'
       tptr=1000._r8
    end if
    do n=1,pbuf_times
       call pbuf_set_field(pbuf2d, m, tptr, start=(/1,n/), kount=(/pcols,1/))
    end do
    deallocate(tptr)

    do lchnk=begchunk,endchunk
       cam_out(lchnk)%tbot(:) = inf
    end do

    !
    ! 3-D fields
    !

    allocate(tptr3d(pcols,pver,begchunk:endchunk))

    fieldname='CLOUD'
    m = pbuf_get_index('CLD')
    call infld(fieldname, fh_ini, dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
         tptr3d, found, grid_map='PHYS')
    if(found) then
       do n = 1, pbuf_times
          call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
       end do
    else
       call pbuf_set_field(pbuf2d, m, 0._r8)
       if (masterproc) write(iulog,*) trim(fieldname), ' initialized to 0.'
    end if

    fieldname='QCWAT'
    m = pbuf_get_index(fieldname,ierr)
    if (m > 0) then
       call infld(fieldname, fh_ini, dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
            tptr3d, found, grid_map='PHYS')
       if(.not. found) then
          call infld('Q',fh_ini,dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
               tptr3d, found, grid_map='PHYS')
          if (found) then
             if (masterproc) write(iulog,*) trim(fieldname), ' initialized with Q'
             if(dycore_is('LR')) call polar_average(pver, tptr3d) 	
          else
             call endrun('  '//trim(subname)//' Error:  Q must be on Initial File')
          end if
       end if
       do n = 1, pbuf_times
          call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
       end do
    end if

    fieldname = 'ICCWAT'
    m = pbuf_get_index(fieldname, ierr)
    if (m > 0) then
       call infld(fieldname, fh_ini, dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
          tptr3d, found, grid_map='phys')
       if(found) then
          do n = 1, pbuf_times
             call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
          end do
       else
          call cnst_get_ind('CLDICE', ixcldice)
          call infld('CLDICE',fh_ini,dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
             tptr3d, found, grid_map='PHYS')
          if(found) then
             do n = 1, pbuf_times
                call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
             end do
          else
             call pbuf_set_field(pbuf2d, m, 0._r8)
          end if
          if (masterproc) then
             if (found) then
                write(iulog,*) trim(fieldname), ' initialized with CLDICE'
             else
                write(iulog,*) trim(fieldname), ' initialized to 0.0'
             end if
          end if
       end if
    end if

    fieldname = 'LCWAT'
    m = pbuf_get_index(fieldname,ierr)
    if (m > 0) then
       call infld(fieldname, fh_ini, dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
            tptr3d, found, grid_map='phys')
       if(found) then
          do n = 1, pbuf_times
             call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
          end do
       else
          allocate(tptr3d_2(pcols,pver,begchunk:endchunk))     
          call cnst_get_ind('CLDICE', ixcldice)
          call cnst_get_ind('CLDLIQ', ixcldliq)
          call infld('CLDICE',fh_ini,dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
               tptr3d, found, grid_map='PHYS')
          call infld('CLDLIQ',fh_ini,dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
               tptr3d_2, found2, grid_map='PHYS')
          if(found .and. found2) then
             tptr3d(:,:,:)=tptr3d(:,:,:)+tptr3d_2(:,:,:)
             if (masterproc) write(iulog,*) trim(fieldname), ' initialized with CLDICE + CLDLIQ'
          else if (found) then ! Data already loaded in tptr3d
             if (masterproc) write(iulog,*) trim(fieldname), ' initialized with CLDICE only'
          else if (found2) then
             tptr3d(:,:,:)=tptr3d_2(:,:,:)
             if (masterproc) write(iulog,*) trim(fieldname), ' initialized with CLDLIQ only'
          end if

          if (found .or. found2) then
             do n = 1, pbuf_times
                call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
             end do
             if(dycore_is('LR')) call polar_average(pver, tptr3d) 	
          else
             call pbuf_set_field(pbuf2d, m, 0._r8)
             if (masterproc)  write(iulog,*) trim(fieldname), ' initialized to 0.0'
          end if
          deallocate(tptr3d_2)
       end if
    end if

    deallocate(tptr3d)
    allocate(tptr3d(pcols,pver,begchunk:endchunk))

    fieldname = 'TCWAT'
    m = pbuf_get_index(fieldname,ierr)
    if (m > 0) then
       call infld(fieldname, fh_ini, dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
            tptr3d, found, grid_map='phys')
       if(.not.found) then
          call infld('T', fh_ini, dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
               tptr3d, found, grid_map='phys')
          if(dycore_is('LR')) call polar_average(pver, tptr3d) 	
          if (masterproc) write(iulog,*) trim(fieldname), ' initialized with T'
       end if
       do n = 1, pbuf_times
          call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
       end do
    end if

    deallocate(tptr3d)
    allocate(tptr3d(pcols,pverp,begchunk:endchunk))

    fieldname = 'TKE'
    m = pbuf_get_index( 'tke')
    call infld(fieldname, fh_ini, dim1name, 'ilev', 'lat', 1, pcols, 1, pverp, begchunk, endchunk, &
         tptr3d, found, grid_map='phys')
    if (found) then
       call pbuf_set_field(pbuf2d, m, tptr3d)
    else
       call pbuf_set_field(pbuf2d, m, 0.01_r8)
       if (masterproc) write(iulog,*) trim(fieldname), ' initialized to 0.01'
    end if


    fieldname = 'KVM'
    m = pbuf_get_index('kvm')
    call infld(fieldname, fh_ini, dim1name, 'ilev', 'lat', 1, pcols, 1, pverp, begchunk, endchunk, &
         tptr3d, found, grid_map='phys')
    if (found) then
       call pbuf_set_field(pbuf2d, m, tptr3d)
    else
       call pbuf_set_field(pbuf2d, m, 0._r8)
       if (masterproc) write(iulog,*) trim(fieldname), ' initialized to 0.'
    end if


    fieldname = 'KVH'
    m = pbuf_get_index('kvh')
    call infld(fieldname, fh_ini, dim1name, 'ilev', 'lat', 1, pcols, 1, pverp, begchunk, endchunk, &
         tptr3d, found, grid_map='phys')
    if (found) then
       call pbuf_set_field(pbuf2d, m, tptr3d)
    else
       call pbuf_set_field(pbuf2d, m, 0._r8)
       if (masterproc) write(iulog,*) trim(fieldname), ' initialized to 0.'
    end if

    deallocate(tptr3d)
    allocate(tptr3d(pcols,pver,begchunk:endchunk))

    fieldname = 'CONCLD'
    m = pbuf_get_index('CONCLD')
    call infld(fieldname, fh_ini, dim1name, 'lev', 'lat', 1, pcols, 1, pver, begchunk, endchunk, &
         tptr3d, found, grid_map='phys')
    if(found) then
       do n = 1, pbuf_times
          call pbuf_set_field(pbuf2d, m, tptr3d, (/1,1,n/),(/pcols,pver,1/))
       end do
    else
       call pbuf_set_field(pbuf2d, m, 0._r8)
       if (masterproc) write(iulog,*) trim(fieldname), ' initialized to 0.'
    end if

    deallocate (tptr3d)

    call initialize_short_lived_species(fh_ini, pbuf2d)
end subroutine phys_inidat


subroutine phys_init( phys_state, phys_tend, pbuf2d, cam_out )

    !----------------------------------------------------------------------- 
    ! 
    ! Initialization of physics package.
    ! 
    !-----------------------------------------------------------------------

    use physics_buffer,     only: physics_buffer_desc, pbuf_initialize, pbuf_get_index
    use physconst,          only: rair, cpair, cpwv, gravit, stebol, epsilo, tmelt, &
                                  latvap, latice, rh2o, rhoh2o, pstd, zvir,         &
                                  karman, rhodair, physconst_init 
    use ref_pres,           only: pref_edge, pref_mid

    use aerosol_intr,       only: aerosol_init
    use carma_intr,         only: carma_init
    use cloud_rad_props,    only: cloud_rad_props_init
    use cam_control_mod,    only: nsrest  ! restart flag
    use check_energy,       only: check_energy_init
    use chemistry,          only: chem_init
    use prescribed_ozone,   only: prescribed_ozone_init
    use prescribed_ghg,     only: prescribed_ghg_init
    use prescribed_aero,    only: prescribed_aero_init
    use aerodep_flx,        only: aerodep_flx_init
    use aircraft_emit,      only: aircraft_emit_init
    use prescribed_volcaero,only: prescribed_volcaero_init
    use cloud_fraction,     only: cldfrc_init
    use co2_cycle,          only: co2_init, co2_transport
    use convect_deep,       only: convect_deep_init
    use convect_shallow,    only: convect_shallow_init
    use cam_diagnostics,    only: diag_init
    use gw_drag,            only: gw_inti
    use cam3_aero_data,     only: cam3_aero_data_on, cam3_aero_data_init
    use cam3_ozone_data,    only: cam3_ozone_data_on, cam3_ozone_data_init
    use radheat,            only: radheat_init
    use radiation,          only: radiation_init
    use cloud_diagnostics,  only: cloud_diagnostics_init
    use stratiform,         only: stratiform_init
    use phys_control,       only: phys_getopts, waccmx_is
    use microp_driver,      only: microp_driver_init
    use macrop_driver,      only: macrop_driver_init
    use conv_water,         only: conv_water_init
    use crm_physics,        only: crm_physics_init
    use tracers,            only: tracers_init
    use aoa_tracers,        only: aoa_tracers_init
    use rayleigh_friction,  only: rayleigh_friction_init
    use pbl_utils,          only: pbl_utils_init
    use vertical_diffusion, only: vertical_diffusion_init
    use dycore,             only: dycore_is
    use phys_debug_util,    only: phys_debug_init
    use rad_constituents,   only: rad_cnst_init
    use aer_rad_props,      only: aer_rad_props_init
#if ( defined WACCM_PHYS )
    use qbo,                only: qbo_init
    use iondrag,            only: iondrag_init
#endif
#if ( defined OFFLINE_DYN )
    use metdata,            only: metdata_phys_init
#endif
    use ionosphere,	   only: ionos_init  ! Initialization of ionosphere module (WACCM-X)
    use majorsp_diffusion,  only: mspd_init   ! Initialization of major species diffusion module (WACCM-X)
    use clubb_intr,         only: clubb_ini_cam
    use sslt_rebin,         only: sslt_rebin_init
    use tropopause,         only: tropopause_init
    use solar_data,         only: solar_data_init
    use rad_solar_var,      only: rad_solar_var_init

    ! Input/output arguments
    type(physics_state), pointer       :: phys_state(:)
    type(physics_tend ), pointer       :: phys_tend(:)
    type(physics_buffer_desc), pointer :: pbuf2d(:,:)

    type(cam_out_t),intent(inout)      :: cam_out(begchunk:endchunk)

    ! local variables
    integer :: lchnk

    logical :: use_SPCAM
    character(len=16) :: microp_scheme 
    logical           :: do_clubb_sgs

    !-----------------------------------------------------------------------

    ! Get microphysics option
    call phys_getopts(microp_scheme_out = microp_scheme)
    call phys_getopts(do_clubb_sgs_out  = do_clubb_sgs )
    call phys_getopts(use_SPCAM_out     = use_SPCAM)

    call physics_type_alloc(phys_state, phys_tend, begchunk, endchunk)

    do lchnk = begchunk, endchunk
       call physics_state_set_grid(lchnk, phys_state(lchnk))
    end do

    !-------------------------------------------------------------------------------------------
    ! Initialize any variables in physconst which are not temporally and/or spatially constant
    !------------------------------------------------------------------------------------------- 
    call physconst_init()

    ! Initialize debugging a physics column
    call phys_debug_init()

    call pbuf_initialize(pbuf2d)

    ! diag_init makes addfld calls for dynamics fields that are output from
    ! the physics decomposition
    call diag_init()

    call check_energy_init()

    call tracers_init()

    ! age of air tracers
    call aoa_tracers_init()

    teout_idx = pbuf_get_index( 'TEOUT')

    ! For adiabatic or ideal physics don't need to initialize any of the
    ! parameterizations below:
    if (adiabatic .or. ideal_phys) return

    if (nsrest .eq. 0) then
       call phys_inidat(cam_out, pbuf2d) 
    end if
    
    ! CAM3 prescribed aerosols
    if (cam3_aero_data_on) call cam3_aero_data_init(phys_state)

    ! Initialize rad constituents and their properties
    call rad_cnst_init()
    call aer_rad_props_init()
    call cloud_rad_props_init()

    ! Initialize some aerosol code
    call aerosol_init(pbuf2d)

    ! initialize carma
    call carma_init()

    ! solar irradiance data modules
    call solar_data_init()


    ! Prognostic chemistry.
    call chem_init(phys_state,pbuf2d)

    ! Prescribed tracers
    call prescribed_ozone_init()
    call prescribed_ghg_init()
    call prescribed_aero_init()
    call aerodep_flx_init()
    call aircraft_emit_init()
    call prescribed_volcaero_init()

    ! co2 cycle            
    if (co2_transport()) then
       call co2_init()
    end if

    ! CAM3 prescribed ozone
    if (cam3_ozone_data_on) call cam3_ozone_data_init(phys_state)

    call gw_inti(cpair, cpwv, gravit, rair, pref_edge)

    call rayleigh_friction_init()

    call pbl_utils_init(gravit, karman, cpair, rair, zvir)
    if (.not. do_clubb_sgs) call vertical_diffusion_init(pbuf2d)

    if ( waccmx_is('ionosphere') .or. waccmx_is('neutral') ) then
       call mspd_init ()
       ! Initialization of ionosphere module if mode set to ionosphere
       if( waccmx_is('ionosphere') ) then
          call ionos_init()
       endif
    endif

    call tsinti(tmelt, latvap, rair, stebol, latice)

    call radiation_init

    call rad_solar_var_init()

    call cloud_diagnostics_init

    call radheat_init(pref_mid)

    call esinti  (epsilo  ,latvap  ,latice  ,rh2o    ,cpair  , tmelt )

    call convect_shallow_init(pref_edge)

    call cldfrc_init

    call convect_deep_init(pref_edge)

    if( microp_scheme .eq. 'RK' ) then
       call stratiform_init()
    elseif( microp_scheme .eq. 'MG' ) then 
       if (.not. do_clubb_sgs) call macrop_driver_init()
       call microp_driver_init(pbuf2d)
       call conv_water_init
    end if
    call inimc(tmelt, rhodair/1000.0_r8, gravit, rh2o)

    ! initiate CLUBB within CAM
    if (do_clubb_sgs) call clubb_ini_cam(pbuf2d)

    if (use_SPCAM) call crm_physics_init

#if ( defined WACCM_PHYS )
    call iondrag_init(pref_mid)
    call qbo_init
#endif

#if ( defined OFFLINE_DYN )
    call metdata_phys_init()
#endif
    call sslt_rebin_init()
    call tropopause_init()

    prec_dp_idx  = pbuf_get_index('PREC_DP')
    snow_dp_idx  = pbuf_get_index('SNOW_DP')
    prec_sh_idx  = pbuf_get_index('PREC_SH')
    snow_sh_idx  = pbuf_get_index('SNOW_SH')

end subroutine phys_init

  !
  !-----------------------------------------------------------------------
  !
! phys_run1 即 CRM 与 Radiaton 的物理参数化方案
subroutine phys_run1(phys_state, ztodt, phys_tend, pbuf2d,  cam_in, cam_out)
    !----------------------------------------------------------------------- 
    ! 
    ! Purpose: 
    ! First part of atmospheric physics package before updating of surface models
    ! 
    !-----------------------------------------------------------------------
    
    use physics_buffer, only : physics_buffer_desc, pbuf_set_field, pbuf_get_chunk, pbuf_old_tim_idx,  pbuf_get_index
    use time_manager,   only: get_nstep
    use cam_diagnostics,only: diag_allocate, diag_physvar_ic
    use check_energy,   only: check_energy_gmean
    use physconst,          only: mwdry, cpair, mwh2o, cpwv
    use physics_buffer,         only: physics_buffer_desc, pbuf_get_chunk, pbuf_allocate
#if (defined BFB_CAM_SCAM_IOP )
    use cam_history,    only: outfld
#endif
    use comsrf,         only: fsns, fsnt, flns, sgh30, flnt, landm, fsds
    use abortutils,     only: endrun
    use phys_grid,    only: gather_chunk_to_field, scatter_field_to_chunk
    use dyn_grid,     only: get_horiz_grid_dim_d
#if ( defined OFFLINE_DYN )
     use metdata,       only: get_met_srf1
#endif
    !
    ! Input arguments
    !
    real(r8), intent(in) :: ztodt            ! physics time step unless nstep=0
    !
    ! Input/Output arguments
    !
    type(physics_state), intent(inout), dimension(begchunk:endchunk) :: phys_state
    type(physics_tend ), intent(inout), dimension(begchunk:endchunk) :: phys_tend

    type(physics_buffer_desc), pointer, dimension(:,:) :: pbuf2d
    type(cam_in_t),                     dimension(begchunk:endchunk) :: cam_in
    type(cam_out_t),                    dimension(begchunk:endchunk) :: cam_out
    !-----------------------------------------------------------------------
    !
    !---------------------------Local workspace-----------------------------
    !
    integer :: c                                 ! indices
    integer :: ncol                              ! number of columns
    integer :: nstep                             ! current timestep number
    
    !++ Han Yilun 
    ! 工作变量
    type(physics_state), dimension(begchunk:endchunk) :: phys_state_temp
    type(physics_tend ), dimension(begchunk:endchunk) :: phys_tend_temp


    integer :: hdim1 ! 144 经度
    integer :: hdim2 ! 96 纬度
    integer :: i, reclen, solin_idx
    real(r8) :: t_chunk_in(pcols,begchunk:endchunk,pver) ! T input chunk 

    real(r8) :: omega_chunk_in(pcols,begchunk:endchunk,pver) ! add by Wang Xin on 2021-11-23
    real(r8) :: pmid_chunk_in(pcols,begchunk:endchunk,pver)
    real(r8) :: pint_chunk_in(pcols,begchunk:endchunk,pver+1)
    real(r8) :: s_chunk_in(pcols,begchunk:endchunk,pver)
    real(r8) :: zm_chunk_in(pcols,begchunk:endchunk,pver)
    real(r8) :: zi_chunk_in(pcols,begchunk:endchunk,pver+1)

    real(r8) :: t_chunk_old(pcols,begchunk:endchunk,pver) ! T input chunk history
    real(r8) :: q_chunk_in(pcols,begchunk:endchunk,pver) ! qv input chunk
    real(r8) :: q_chunk_old(pcols,begchunk:endchunk,pver) ! qv input chunk history
    real(r8) :: dTls_chunk_in(pcols,begchunk:endchunk,pver) ! dT/dt_ls large scale temperature forcing input chunk
    real(r8) :: dqvls_chunk_in(pcols,begchunk:endchunk,pver) ! dqv/dt_ls large scale water vapor forcing input chunk
    real(r8) :: ps_chunk_in(pcols,begchunk:endchunk,1) ! Surface pressure input chunk 
    real(r8) :: solin_chunk_in(pcols,begchunk:endchunk,1) ! Incoming solar radiation input chunk 
    
    real(r8) :: dT_chunk_out(pcols,begchunk:endchunk,pver) ! NN heating ds/dt recieve chunk
    real(r8) :: dqv_chunk_out(pcols,begchunk:endchunk,pver) ! NN moistening rate dqv/dt recieve chunk 
    real(r8) :: cp_chunk_out(pcols,begchunk:endchunk,1) ! NN Precipitation recieve chunk
    real(r8) :: flns_chunk_out(pcols,begchunk:endchunk,1) ! NN FLNS recieve chunk
    real(r8) :: flnt_chunk_out(pcols,begchunk:endchunk,1) ! NN FLNT recieve chunk
    real(r8) :: fsns_chunk_out(pcols,begchunk:endchunk,1) ! NN FSNS recieve chunk
    real(r8) :: fsnt_chunk_out(pcols,begchunk:endchunk,1) ! NN FSNT recieve chunk
    real(r8) :: sols_chunk_out(pcols,begchunk:endchunk,1) ! NN SOLS recieve chunk
    real(r8) :: soll_chunk_out(pcols,begchunk:endchunk,1) ! NN SOLL recieve chunk
    real(r8) :: solsd_chunk_out(pcols,begchunk:endchunk,1) ! NN SOLSD recieve chunk
    real(r8) :: solld_chunk_out(pcols,begchunk:endchunk,1) ! NN SOLLD recieve chunk
    real(r8) :: fsds_chunk_out(pcols,begchunk:endchunk,1) ! NN FSDS recieve chunk

    real(r8) :: dT_chunk_in(pcols,begchunk:endchunk,pver) ! NN heating ds/dt recieve chunk
    real(r8) :: dqv_chunk_in(pcols,begchunk:endchunk,pver) ! NN moistening rate dqv/dt recieve chunk 
    real(r8) :: cp_chunk_in(pcols,begchunk:endchunk,1) ! NN Precipitation recieve chunk
    real(r8) :: flns_chunk_in(pcols,begchunk:endchunk,1) ! NN FLNS recieve chunk
    real(r8) :: flnt_chunk_in(pcols,begchunk:endchunk,1) ! NN FLNT recieve chunk
    real(r8) :: fsns_chunk_in(pcols,begchunk:endchunk,1) ! NN FSNS recieve chunk
    real(r8) :: fsnt_chunk_in(pcols,begchunk:endchunk,1) ! NN FSNT recieve chunk


    real(r8) :: test_a(5)
    real(kind=8) :: test_b(5)

    real(r8) :: test_a_1(5)
    real(kind=8) :: test_b_1(5)
    logical :: file_e

    real(kind=8),allocatable :: t_field_in(:,:,:) ! T input field 

    real(kind=8), allocatable :: omega_field_in(:,:,:) ! omega input field add by Wang Xin on 2021-11-23
    real(kind=8), allocatable :: pmid_field_in(:,:,:)  !  pmid input field
    real(kind=8), allocatable :: pint_field_in(:,:,:)  !  pmid input field
    real(kind=8), allocatable :: s_field_in(:,:,:)     !     s input field
    real(kind=8), allocatable :: zm_field_in(:,:,:)    !    zm input field
    real(kind=8), allocatable :: zi_field_in(:,:,:)    !    zi input field

    real(kind=8),allocatable :: q_field_in(:,:,:) ! qv input field 
    real(kind=8),allocatable :: dTls_field_in(:,:,:) ! dT/dt_ls input field 
    real(kind=8),allocatable :: dqvls_field_in(:,:,:) ! dqv/dt_ls input field 
    real(kind=8),allocatable :: ps_field_in(:,:,:) ! Surface pressure input field 
    real(kind=8),allocatable :: solin_field_in(:,:,:) ! SOLIN input field 

    real(kind=8),allocatable :: dT_field_out(:,:,:) ! dT/dt output field
    real(kind=8),allocatable :: dqv_field_out(:,:,:) ! dqv/dt output field
    real(kind=8),allocatable :: cp_field_out(:,:,:) ! precipitation output field
    real(kind=8),allocatable :: flns_field_out(:,:,:) ! flns output field 
    real(kind=8),allocatable :: flnt_field_out(:,:,:) ! flnt output field 
    real(kind=8),allocatable :: fsns_field_out(:,:,:) ! fsns output field 
    real(kind=8),allocatable :: fsnt_field_out(:,:,:) ! fsnt output field 
    real(kind=8),allocatable :: sols_field_out(:,:,:) ! sols output field 
    real(kind=8),allocatable :: soll_field_out(:,:,:) ! soll output field 
    real(kind=8),allocatable :: solsd_field_out(:,:,:) ! solsd output field 
    real(kind=8),allocatable :: solld_field_out(:,:,:) ! solld output field 
    real(kind=8),allocatable :: fsds_field_out(:,:,:) ! fsds output field 

    real(kind=8),allocatable :: dT_field_in(:,:,:) ! dT/dt output field
    real(kind=8),allocatable :: dqv_field_in(:,:,:) ! dqv/dt output field
    real(kind=8),allocatable :: cp_field_in(:,:,:) ! precipitation output field
    real(kind=8),allocatable :: flns_field_in(:,:,:) ! flns output field 
    real(kind=8),allocatable :: flnt_field_in(:,:,:) ! flnt output field 
    real(kind=8),allocatable :: fsns_field_in(:,:,:) ! fsns output field 
    real(kind=8),allocatable :: fsnt_field_in(:,:,:) ! fsnt output field 

    ! real(kind=8) :: start_time, end_time ! check perfermance

    integer::k ! IO control
   !-- Han Yilun

#if (! defined SPMD)
    integer  :: mpicom = 0
#endif
    type(physics_buffer_desc), pointer :: phys_buffer_chunk(:)

    call t_startf ('physpkg_st1')
    nstep = get_nstep()

#if ( defined OFFLINE_DYN )
    !
    ! if offline mode set SNOWH and TS for micro-phys
    !
    call get_met_srf1( cam_in )
#endif

    ! The following initialization depends on the import state (cam_in)
    ! being initialized.  This isn't true when cam_init is called, so need
    ! to postpone this initialization to here.
    if (nstep == 0 .and. phys_do_flux_avg()) call flux_avg_init(cam_in,  pbuf2d)

    ! Compute total energy of input state and previous output state
    call t_startf ('chk_en_gmean')
    call check_energy_gmean(phys_state, pbuf2d, ztodt, nstep)
    call t_stopf ('chk_en_gmean')

    call t_stopf ('physpkg_st1')

    if ( adiabatic .or. ideal_phys )then
       call t_startf ('bc_physics')
       call phys_run1_adiabatic_or_ideal(ztodt, phys_state, phys_tend,  pbuf2d)
       call t_stopf ('bc_physics')
    else
       call t_startf ('physpkg_st1')

       call pbuf_allocate(pbuf2d, 'physpkg')
       call diag_allocate()

       !-----------------------------------------------------------------------
       ! Advance time information
       !-----------------------------------------------------------------------

       call phys_timestep_init( phys_state, cam_out, pbuf2d)

       call t_stopf ('physpkg_st1')

#ifdef TRACER_CHECK
       call gmean_mass ('before tphysbc DRY', phys_state)
#endif


       !-----------------------------------------------------------------------
       ! Tendency physics before flux coupler invocation
       !-----------------------------------------------------------------------
       !

#if (defined BFB_CAM_SCAM_IOP )
       do c=begchunk, endchunk
          call outfld('Tg',cam_in(c)%ts, pcols, c)
       end do
#endif

       call t_barrierf('sync_bc_physics', mpicom)
       call t_startf ('bc_physics')
       call t_adj_detailf(+1)

    !############################################################
    !++ Input to GPU Han Yilun
    ! check for lchnk to field
    ! 2020-11-30 test lchnk (wx)
    call mpi_comm_rank (mpicom, iam, ier) 
    ! if( nstep == 1 ) then

    ! ! check nncrm perfermance (begin)
    ! start_time = MPI_Wtime()

    if( nstep >= 0+2 ) then! if( nstep >= 0+2 ) then
      do c = begchunk, endchunk

         t_chunk_in(:,c,:)  = phys_state(c)%t(:,:)

         omega_chunk_in(:,c,:) = phys_state(c)%omega(:,:) ! add by Wang Xin on 2021-11-23
         pmid_chunk_in(:,c,:)  = phys_state(c)%pmid(:,:)
         s_chunk_in(:,c,:)     = phys_state(c)%s(:,:)
         zm_chunk_in(:,c,:)    = phys_state(c)%zm(:,:)
         zi_chunk_in(:,c,:)    = phys_state(c)%zi(:,:)
         pint_chunk_in(:,c,:)  = phys_state(c)%pint(:,:)

         q_chunk_in(:,c,:)  = phys_state(c)%q(:,:,1)
         ps_chunk_in(:,c,1) = phys_state(c)%ps(:)
         dqvls_chunk_in(:,c,:) = (q_chunk_in(:,c,:) - phys_state(c)%q0(:,:,1))/ztodt
         dTls_chunk_in(:,c,:)  = (t_chunk_in(:,c,:) - phys_state(c)%t0(:,:))/ztodt

         call get_insolation(phys_state(c), solin_chunk_in(:,c,1))

         if (use_NN_couple) then
            phys_state_temp(c) = phys_state(c)
            phys_tend_temp(c) = phys_tend(c)
         endif

      enddo

      call get_horiz_grid_dim_d(hdim1, hdim2) ! get hdim1, hdim2

      allocate(t_field_in(hdim1, hdim2, pver))      ! hdim1 - 144, hdim2 - 96, pver - 30

      allocate(omega_field_in(hdim1, hdim2, pver))  ! hdim1 - 144, hdim2 - 96, pver - 30  add by Wang Xin on 2021-11-23 
      allocate(pmid_field_in(hdim1, hdim2, pver))
      allocate(pint_field_in(hdim1, hdim2, pver+1))
      allocate(s_field_in(hdim1, hdim2, pver))
      allocate(zm_field_in(hdim1, hdim2, pver))
      allocate(zi_field_in(hdim1, hdim2, pver+1))

      allocate(q_field_in(hdim1, hdim2, pver))      ! hdim1 - 144, hdim2 - 96, pver - 30
      allocate(dTls_field_in(hdim1, hdim2, pver))   ! hdim1 - 144, hdim2 - 96, pver - 30
      allocate(dqvls_field_in(hdim1, hdim2, pver))  ! hdim1 - 144, hdim2 - 96, pver - 30
      allocate(ps_field_in(hdim1, hdim2, 1))        ! hdim1 - 144, hdim2 - 96
      allocate(solin_field_in(hdim1, hdim2, 1))     ! hdim1 - 144, hdim2 - 96
      
      allocate(dT_field_out(hdim1, hdim2, pver))  ! hdim1 - 144, hdim2 - 96, pver - 30
      allocate(dqv_field_out(hdim1, hdim2, pver)) ! hdim1 - 144, hdim2 - 96, pver - 30
      allocate(cp_field_out(hdim1, hdim2, 1))     ! hdim1 - 144, hdim2 - 96
      allocate(flns_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(flnt_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(fsns_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(fsnt_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(sols_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(soll_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(solsd_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(solld_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(fsds_field_out(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96

      allocate(dT_field_in(hdim1, hdim2, pver))  ! hdim1 - 144, hdim2 - 96, pver - 30
      allocate(dqv_field_in(hdim1, hdim2, pver)) ! hdim1 - 144, hdim2 - 96, pver - 30
      allocate(cp_field_in(hdim1, hdim2, 1))     ! hdim1 - 144, hdim2 - 96
      allocate(flns_field_in(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(flnt_field_in(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(fsns_field_in(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      allocate(fsnt_field_in(hdim1, hdim2, 1))   ! hdim1 - 144, hdim2 - 96
      
      t_field_in(:,:,:) = 0.0_r8

      call gather_chunk_to_field (1, 1, pver, hdim1, t_chunk_in, t_field_in)

      call gather_chunk_to_field (1, 1, pver,   hdim1, omega_chunk_in, omega_field_in) ! add by Wang Xin on 2021-11-23 
      call gather_chunk_to_field (1, 1, pver,   hdim1, pmid_chunk_in,  pmid_field_in)
      call gather_chunk_to_field (1, 1, pver+1, hdim1, pint_chunk_in,  pint_field_in)
      call gather_chunk_to_field (1, 1, pver,   hdim1, s_chunk_in,     s_field_in)
      call gather_chunk_to_field (1, 1, pver,   hdim1, zm_chunk_in,    zm_field_in)
      call gather_chunk_to_field (1, 1, pver+1, hdim1, zi_chunk_in,    zi_field_in)      

      call gather_chunk_to_field (1, 1, pver, hdim1, q_chunk_in, q_field_in)
      call gather_chunk_to_field (1, 1, pver, hdim1, dTls_chunk_in, dTls_field_in)
      call gather_chunk_to_field (1, 1, pver, hdim1, dqvls_chunk_in, dqvls_field_in)
      call gather_chunk_to_field (1, 1, 1, hdim1, ps_chunk_in, ps_field_in)
      call gather_chunk_to_field (1, 1, 1, hdim1, solin_chunk_in, solin_field_in)
      ! print *, "PID:",iam,"T:",t_field_in(10,:,pver)

      ! check t_field_in by generate .nc file
      do c = begchunk, endchunk
          call outfld('T_Cin', phys_state(c)%t(:,:), pcols, c)
      end do

      if (masterproc) then
        
         ! do i = 1, hdim1
         !     print*, "hdim1 NO:", i,"dqv_ls:",dqvls_field_in(:,:,30)
         ! enddo

         ! test_a =0.d0
         ! test_b = 0.d0

         ! test_a(1) = 2.d0
         ! test_b(1) = 2.d0

         ! inquire(iolength=reclen) test_a
         ! print*, "test_a reclen", reclen
         ! open(15, file='test_a.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         ! write(15,rec=1)test_a
         ! close(15)

         ! inquire(iolength=reclen) test_b
         ! print*, "test_b reclen", reclen
         ! open(15, file='test_b.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         ! write(15,rec=1)test_b
         ! read(15, rec=1)test_b_1
         ! close(15)
         ! print*,"test_b_1", test_b_1

         print*, "If Flag 1 exit ..."
         inquire(file='/cust_users/x-w19/data_buffer/buffer_flag_1.log', exist=file_e)
         if ( file_e ) then
            print*, "ERROR: flag1 exit"
            stop
         endif

         inquire(iolength=reclen) t_field_in(:,:,1)

         !print*, "reclen:", reclen
         !print*, hdim1, hdim2
         open(4, file='/cust_users/x-w19/data_buffer/T.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)

         open(6,  file='/cust_users/x-w19/data_buffer/omega.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         open(7,  file='/cust_users/x-w19/data_buffer/pmid.bin',  status = 'replace', access='direct', form='unformatted', recl=reclen)
         open(8,  file='/cust_users/x-w19/data_buffer/pint.bin',  status = 'replace', access='direct', form='unformatted', recl=reclen)
         open(9,  file='/cust_users/x-w19/data_buffer/s.bin',     status = 'replace', access='direct', form='unformatted', recl=reclen)
         open(10, file='/cust_users/x-w19/data_buffer/zm.bin',    status = 'replace', access='direct', form='unformatted', recl=reclen)
         open(11, file='/cust_users/x-w19/data_buffer/zi.bin',    status = 'replace', access='direct', form='unformatted', recl=reclen)

         open(5,  file='/cust_users/x-w19/data_buffer/Q.bin',     status = 'replace', access='direct', form='unformatted', recl=reclen)
         open(14, file='/cust_users/x-w19/data_buffer/dTls.bin',  status = 'replace', access='direct', form='unformatted', recl=reclen)
         open(15, file='/cust_users/x-w19/data_buffer/dqvls.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         !open(unit = 1, status = 'replace', iostat = ioerror, format = 'unformatted', access = 'direct', recl = 84 + N * 50, file = 'c:\temp\test.stl')
          do k = 1, pver
              write(4, rec=k) t_field_in(:,:,k)      ! 存储

              write(6, rec=k)  omega_field_in(:,:,k) ! add by Wang Xin on 2021-11-23
              write(7, rec=k)  pmid_field_in(:,:,k)
              write(8, rec=k)  pint_field_in(:,:,k)
              write(9, rec=k)  s_field_in(:,:,k)
              write(10, rec=k) zm_field_in(:,:,k)
              write(11, rec=k) zi_field_in(:,:,k)

              write(5, rec=k)  q_field_in(:,:,k)      ! 存储
              write(14, rec=k) dTls_field_in(:,:,k)  ! 存储
              write(15, rec=k) dqvls_field_in(:,:,k) ! 存储
              !print*, "Master write bin k: ",k
          end do
          
          ! the levels of pint and zi are 31 (add by Wang Xin on 2021-11-23)
          write(8, rec=31)   pint_field_in(:,:,31)
          write(11, rec=31)  zi_field_in(:,:,31)

          close(4)

          close(6) ! add by Wang Xin on 2021-11-23
          close(7)
          close(8)
          close(9)
          close(10)
          close(11)

          close(5)
          close(14)
          close(15)
      
          open(4, file='/cust_users/x-w19/data_buffer/ps.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
          write(4, rec=1) ps_field_in(:,:,1) ! 存储
          close(4)

          open(5, file='/cust_users/x-w19/data_buffer/solin.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
          write(5, rec=1) solin_field_in(:,:,1) ! 存储
          close(5)
          !print*, "Master write finished"

          open(5, file ='/cust_users/x-w19/data_buffer/buffer_flag_1.log', status = 'new')
          close(5)

         ! 请在这里写向GPU 输出变量 write t_field_in
         ! print *, "Master PID:",iam,"T:",t_field_in(10,:,pver)
         ! do i = 1, hdim1
         !    print*, "hdim1 NO:", i,"T:",t_field_in(i,:,pver)
         ! enddo
      else
         t_field_in(:,:,:)=0.d0
      endif

    end if
    !#######################################################################

      !++++++++++++++++++++++++++++++++++++++++++++
       !##########################################################################
       !++ Han Yilun Get Output From GPU
       ! if(nstep==1)then
       if (nstep >= 0+2) then
         dT_field_out(:,:,:)   = 0.0_r8
         dqv_field_out(:,:,:)  = 0.0_r8
         cp_field_out(:,:,:)   = 0.0_r8
         flns_field_out(:,:,:) = 0.0_r8
         flnt_field_out(:,:,:) = 0.0_r8
         fsns_field_out(:,:,:) = 0.0_r8
         fsnt_field_out(:,:,:) = 0.0_r8

         if (masterproc) then

            ! check the file exist, if exist than delete
              write(*,*) 'Checking the flag_2 exist...'
loop1:        do while(1)
               inquire(file='/cust_users/x-w19/data_buffer/buffer_flag_2.log', exist=file_e)

               if ( file_e ) then
                  write(*,*) 'The flag_2 exists, deleting the file'
                  open(29, file='/cust_users/x-w19/data_buffer/buffer_flag_2.log', form='unformatted')  ! delete the file
                  close(29, status='delete')
                  write(*,*) 'The flag_2 has been deleted!'
                  exit loop1
               ! else
               !    write(*,*) 'The file does not exist.'
               end if
            end do loop1

            open(4, file='/cust_users/x-w19/data_buffer/stend.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            open(5, file='/cust_users/x-w19/data_buffer/qtend.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            !open(unit = 1, status = 'replace', iostat = ioerror, format = 'unformatted', access = 'direct', recl = 84 + N * 50, file = 'c:\temp\test.stl')
            do k = 1, pver
               read(4, rec=k) dT_field_out(:,:,k)
               read(5, rec=k) dqv_field_out(:,:,k) 
            !   print*, "Master read bin k: ",k
            end do
            !print*, "Master read finished"
            close(4)
            close(5)

            ! open(4, file='/cust_users/x-w19/data_buffer/cp.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            ! read(4, rec=1) cp_field_out(:,:,1)
            ! !print*, "Master read finished"
            ! close(4)
            open(4, file='/cust_users/x-w19/data_buffer/flns.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) flns_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/flnt.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) flnt_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/fsns.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) fsns_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/fsnt.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) fsnt_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/sols.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) sols_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/soll.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) soll_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/solsd.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) solsd_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/solld.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) solld_field_out(:,:,1)
            close(4)
            open(4, file='/cust_users/x-w19/data_buffer/fsds.bin', status = 'old',access='direct', form='unformatted', recl=reclen)
            read(4, rec=1) fsds_field_out(:,:,1)
            close(4)

            !t_field_out = t_field_in !请在这里接收返回变量
         endif

         dT_chunk_out = 0.d0
         dqv_chunk_out = 0.d0
         cp_chunk_out = 0.d0
         flns_chunk_out = 0.d0
         flnt_chunk_out = 0.d0
         fsns_chunk_out = 0.d0
         fsnt_chunk_out = 0.d0

         call scatter_field_to_chunk(1, 1 , pver, hdim1, dT_field_out , dT_chunk_out)
         call scatter_field_to_chunk(1, 1 , pver, hdim1, dqv_field_out , dqv_chunk_out)
         ! call scatter_field_to_chunk(1, 1 , 1, hdim1, cp_field_out , cp_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, flns_field_out , flns_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, flnt_field_out , flnt_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, fsns_field_out , fsns_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, fsnt_field_out , fsnt_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, sols_field_out , sols_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, soll_field_out , soll_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, solsd_field_out , solsd_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, solld_field_out , solld_chunk_out)
         call scatter_field_to_chunk(1, 1 , 1, hdim1, fsds_field_out , fsds_chunk_out)

         ! end_time = MPI_Wtime()
         ! if (masterproc) then
         !    write(iulog,*) 'NNCRM tooks ', end_time - start_time, ' seconds'
         ! endif

         do c = begchunk, endchunk
            
            ! check nn-crm output by generate .nc file
            call outfld('qv_nn_in', phys_state(c)%q(:,:,1),   pcols, c)
            call outfld('T_nn_in',  phys_state(c)%t(:,:),   pcols, c)
            call outfld('dqvls_nn_in', dqvls_chunk_in(:,c,:),   pcols, c)
            call outfld('dTls_nn_in',  dTls_chunk_in(:,c,:),   pcols, c)
            call outfld('solin_nn_in',  solin_chunk_in(:,c,1),   pcols, c)
            call outfld('ps_nn_in',  phys_state(c)%ps(:),   pcols, c)
            call outfld('stend', dT_chunk_out(:,c,:),   pcols, c)
            call outfld('qtend', dqv_chunk_out(:,c,:),  pcols, c)
        !    call outfld('cp',    cp_chunk_out(:,c,1),   pcols, c)
            call outfld('flns',  flns_chunk_out(:,c,1), pcols, c)
            call outfld('flnt',  flnt_chunk_out(:,c,1), pcols, c)
            call outfld('fsns',  fsns_chunk_out(:,c,1), pcols, c)
            call outfld('fsnt',  fsnt_chunk_out(:,c,1), pcols, c)
            call outfld('sols',  sols_chunk_out(:,c,1), pcols, c)
            call outfld('soll',  soll_chunk_out(:,c,1), pcols, c)
            call outfld('solsd',  solsd_chunk_out(:,c,1), pcols, c)
            call outfld('solld',  solld_chunk_out(:,c,1), pcols, c)
            call outfld('fsds',  fsds_chunk_out(:,c,1), pcols, c)
           
         end do

       end if


!$OMP PARALLEL DO PRIVATE (C, phys_buffer_chunk)
       do c=begchunk, endchunk
          !
          ! Output physics terms to IC file
          !
          phys_buffer_chunk => pbuf_get_chunk(pbuf2d, c)

          call t_startf ('diag_physvar_ic')
          call diag_physvar_ic ( c,  phys_buffer_chunk, cam_out(c), cam_in(c) )
          call t_stopf ('diag_physvar_ic')

          call tphysbc (ztodt,                                                            &
                        fsns(1,c), fsnt(1,c), flns(1,c), flnt(1,c), phys_state(c),        &
                        phys_tend(c), phys_buffer_chunk,  fsds(1,c), landm(1,c),          &
                        sgh30(1,c), cam_out(c), cam_in(c),                                &
                        dT_chunk_out(:,c,:), dqv_chunk_out(:,c,:), cp_chunk_out(:,c,1),   &
                        flns_chunk_out(:,c,1), flnt_chunk_out(:,c,1), fsns_chunk_out(:,c,1), fsnt_chunk_out(:,c,1), &
                        sols_chunk_out(:,c,1), soll_chunk_out(:,c,1), solsd_chunk_out(:,c,1), solld_chunk_out(:,c,1), fsds_chunk_out(:,c,1) )
       end do

       call t_adj_detailf(-1)
       call t_stopf ('bc_physics')

    ! end if

      !+++++++++++++++++++++++++++++++++++++++++++
      !check output
       ! if( nstep == 1 ) then
       if( nstep >= 0+2 ) then ! changed by Han Yilun 2021-02-07
         do c = begchunk, endchunk
   
            dT_chunk_in(:,c,:)  = (phys_state(c)%t(:,:)   - t_chunk_in(:,c,:))/ztodt*cpair
            dqv_chunk_in(:,c,:) = (phys_state(c)%q(:,:,1) - q_chunk_in(:,c,:))/ztodt
            
            ! cp_chunk_in(:,c,1) = cam_out(c)%precc(:)
            ncol = phys_state(c)%ncol
            do i = 1, ncol
              cp_chunk_in(i,c,1) = cam_out(c)%precc(i)
            end do

            flns_chunk_in(:,c,1) = flns(:,c)
            flnt_chunk_in(:,c,1) = flnt(:,c)
            fsns_chunk_in(:,c,1) = fsns(:,c)
            fsnt_chunk_in(:,c,1) = fsnt(:,c)
            !print*, "output to chuch complete"
         end do

         ! call gather_chunk_to_field (1, 1, pver, hdim1, dT_chunk_in, dT_field_in)
         ! call gather_chunk_to_field (1, 1, pver, hdim1, dqv_chunk_in, dqv_field_in)
         ! call gather_chunk_to_field (1, 1, 1, hdim1, cp_chunk_in, cp_field_in)
         ! call gather_chunk_to_field (1, 1, 1, hdim1, flns_chunk_in, flns_field_in)
         ! call gather_chunk_to_field (1, 1, 1, hdim1, flnt_chunk_in, flnt_field_in)
         ! call gather_chunk_to_field (1, 1, 1, hdim1, fsns_chunk_in, fsns_field_in)
         ! call gather_chunk_to_field (1, 1, 1, hdim1, fsnt_chunk_in, fsnt_field_in)

          ! ! check crm output by generate .nc file
          ! do c = begchunk, endchunk
          !     call outfld('stend_check', dT_chunk_in(:,c,:),   pcols, c)
          !     call outfld('qtend_check', dqv_chunk_in(:,c,:),  pcols, c)
          !     call outfld('cp_check',    cp_chunk_in(:,c,1),   pcols, c)
          !     call outfld('flns_check',  flns_chunk_in(:,c,1), pcols, c)
          !     call outfld('flnt_check',  flnt_chunk_in(:,c,1), pcols, c)
          !     call outfld('fsns_check',  fsns_chunk_in(:,c,1), pcols, c)
          !     call outfld('fsnt_check',  fsnt_chunk_in(:,c,1), pcols, c)
          ! end do
                                   
         ! if (masterproc) then
         !    inquire(iolength=reclen) dT_field_in(:,:,1)

         !    print*, "Begin write outputs for check"
         !    print*, "reclen:", reclen

         !    open(4, file='/cust_users/x-w19/data_buffer/stend_check.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         !    open(5, file='/cust_users/x-w19/data_buffer/qtend_check.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
            
         !    !open(unit = 1, status = 'replace', iostat = ioerror, format = 'unformatted', access = 'direct', recl = 84 + N * 50, file = 'c:\temp\test.stl')
         !    do k = 1, pver
         !       write(4, rec=k) dT_field_in(:,:,k) ! 存储
         !       write(5, rec=k) dqv_field_in(:,:,k) ! 存储
         !       print*, "Output write bin k: ",k
         !    end do
            
         !    close(4)
         !    close(5)
         
         !    open(4, file='/cust_users/x-w19/data_buffer/cp_check.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         !    write(4, rec=1) cp_field_in(:,:,1) ! 存储
         !    close(4)
         !    open(4, file='/cust_users/x-w19/data_buffer/flns_check.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         !    write(4, rec=1) flns_field_in(:,:,1) ! 存储
         !    close(4)
         !    open(4, file='/cust_users/x-w19/data_buffer/flnt_check.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         !    write(4, rec=1) flnt_field_in(:,:,1) ! 存储
         !    close(4)
         !    open(4, file='/cust_users/x-w19/data_buffer/fsns_check.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         !    write(4, rec=1) fsns_field_in(:,:,1) ! 存储
         !    close(4)
         !    open(4, file='/cust_users/x-w19/data_buffer/fsnt_check.bin', status = 'replace', access='direct', form='unformatted', recl=reclen)
         !    write(4, rec=1) fsnt_field_in(:,:,1) ! 存储
         !    close(4)
     
         ! end if

      end if

       do c= begchunk, endchunk
         t_chunk_old(:,c,:) = phys_state(c)%t(:,:)
         q_chunk_old(:,c,:) = phys_state(c)%q(:,:,1)
       enddo

       ! ! check Phys_Run1 perf by Wang Xin on 2021-05-11
       ! end_time = MPI_Wtime()
       ! if (masterproc) then
       !    write(iulog,*) 'Phys Run1 tooks ', end_time - start_time, ' seconds'
       ! endif

       !##########################################################################

       ! Don't call the rest in CRM mode
       if(single_column.and.scm_crm_mode) return

#ifdef TRACER_CHECK
       call gmean_mass ('between DRY', phys_state)
#endif
    end if

end subroutine phys_run1

  !
  !-----------------------------------------------------------------------
  !

subroutine phys_run1_adiabatic_or_ideal(ztodt, phys_state, phys_tend,  pbuf2d)
    !----------------------------------------------------------------------- 
    ! 
    ! Purpose: 
    ! Physics for adiabatic or idealized physics case.
    ! 
    !-----------------------------------------------------------------------
    use physics_buffer,   only: physics_buffer_desc, pbuf_set_field, pbuf_get_chunk, pbuf_old_tim_idx
    use time_manager,     only: get_nstep
    use cam_diagnostics,  only: diag_phys_writeout
    use check_energy,     only: check_energy_fix, check_energy_chng
    use dycore,           only: dycore_is

    !
    ! Input arguments
    !
    real(r8), intent(in) :: ztodt            ! physics time step unless nstep=0
    !
    ! Input/Output arguments
    !
    type(physics_state), intent(inout), dimension(begchunk:endchunk) :: phys_state
    type(physics_tend ), intent(inout), dimension(begchunk:endchunk) :: phys_tend

    type(physics_buffer_desc), pointer :: pbuf2d(:,:)
    !-----------------------------------------------------------------------
    !---------------------------Local workspace-----------------------------
    !
    integer             :: c               ! indices
    integer             :: nstep           ! current timestep number
    type(physics_ptend) :: ptend           ! indivdual parameterization tendencies
    real(r8)            :: flx_heat(pcols) ! effective sensible heat flux
    real(r8)            :: zero(pcols)     ! array of zeros

    ! physics buffer field for total energy
    integer itim, ncol
    real(r8), pointer, dimension(:) :: teout
    logical, SAVE :: first_exec_of_phys_run1_adiabatic_or_ideal  = .TRUE.
    !-----------------------------------------------------------------------

    nstep = get_nstep()
    zero  = 0._r8

    ! Associate pointers with physics buffer fields
    itim = pbuf_old_tim_idx()
    if (first_exec_of_phys_run1_adiabatic_or_ideal) then
       first_exec_of_phys_run1_adiabatic_or_ideal  = .FALSE.
    endif
!$OMP PARALLEL DO PRIVATE (C, NCOL, PTEND, FLX_HEAT)
    do c=begchunk, endchunk

       ncol = get_ncols_p(c)

       ! Initialize the physics tendencies to zero.
       call physics_tend_init(phys_tend(c))

       ! Dump dynamics variables to history buffers
       call diag_phys_writeout(phys_state(c))

       if (dycore_is('LR')) then
          call physics_ptend_init(ptend)
          call check_energy_fix(phys_state(c), ptend, nstep, flx_heat)
          call physics_update(phys_state(c), phys_tend(c), ptend, ztodt)
          call check_energy_chng(phys_state(c), phys_tend(c), "chkengyfix", nstep, ztodt, &
               zero, zero, zero, flx_heat)
       end if

       if ( ideal_phys )then
          call t_startf('tphysidl')
          call tphysidl(ztodt, phys_state(c), phys_tend(c))
          call t_stopf('tphysidl')
       end if

       ! Save total enery after physics for energy conservation checks
       call pbuf_set_field(pbuf_get_chunk(pbuf2d, c), teout_idx, phys_state(c)%te_cur)


    end do

end subroutine phys_run1_adiabatic_or_ideal

  !
  !-----------------------------------------------------------------------
  !
! phys_run2() 函数即计算边界层, 是 SPCAM 与 NNCAM 中 ... 的传统物理参数和方案
subroutine phys_run2(phys_state, ztodt, phys_tend, pbuf2d, cam_out, &
                                                           cam_in )
    !----------------------------------------------------------------------- 
    ! 
    ! Purpose: 
    ! Second part of atmospheric physics package after updating of surface models
    ! 
    !-----------------------------------------------------------------------
    use physics_buffer,         only: physics_buffer_desc, pbuf_get_chunk, pbuf_deallocate, pbuf_update_tim_idx
    use mo_lightning,   only: lightning_no_prod
    use time_manager,   only: get_nstep

    use cam_diagnostics,only: diag_deallocate, diag_surf
    use comsrf,         only: trefmxav, trefmnav, sgh, sgh30, fsds 
    use physconst,      only: stebol, latvap, cpair
    use carma_intr,     only: carma_accumulate_stats
#if ( defined OFFLINE_DYN )
    use metdata,        only: get_met_srf2
#endif
    !
    ! Input arguments
    !
    real(r8), intent(in) :: ztodt                       ! physics time step unless nstep=0
    !
    ! Input/Output arguments
    !
    type(physics_state), intent(inout), dimension(begchunk:endchunk) :: phys_state
    type(physics_tend ), intent(inout), dimension(begchunk:endchunk) :: phys_tend
    type(physics_buffer_desc),pointer, dimension(:,:)     :: pbuf2d

    type(cam_out_t),     intent(inout), dimension(begchunk:endchunk) :: cam_out
    type(cam_in_t),      intent(inout), dimension(begchunk:endchunk) :: cam_in
    !
    !-----------------------------------------------------------------------
    !---------------------------Local workspace-----------------------------
    !
    integer :: c                                 ! chunk index
    integer :: ncol                              ! number of columns
#if (! defined SPMD)
    integer  :: mpicom = 0
#endif
    type(physics_buffer_desc),pointer, dimension(:)     :: phys_buffer_chunk
   
    integer :: nstep 
    real(r8) :: t_chunk_in(pcols,begchunk:endchunk,pver) ! T input chunk 
    real(r8) :: q_chunk_in(pcols,begchunk:endchunk,pver) ! qv input chunk
    real(r8) :: dT_chunk_in(pcols,begchunk:endchunk,pver) ! NN heating ds/dt recieve chunk
    real(r8) :: dqv_chunk_in(pcols,begchunk:endchunk,pver) ! NN moistening rate dqv/dt recieve chunk 
    !
    ! If exit condition just return
    !

    if(single_column.and.scm_crm_mode) return

    if ( adiabatic .or. ideal_phys ) return
    !-----------------------------------------------------------------------
    ! Tendency physics after coupler 
    ! Not necessary at terminal timestep.
    !-----------------------------------------------------------------------
    !
#if ( defined OFFLINE_DYN )
    !
    ! if offline mode set SHFLX QFLX TAUX TAUY for vert diffusion
    !
    call get_met_srf2( cam_in )
#endif
    ! Set lightning production of NO
    call t_startf ('lightning_no_prod')
    call lightning_no_prod( phys_state, pbuf2d,  cam_in )
    call t_stopf ('lightning_no_prod')

    call t_barrierf('sync_ac_physics', mpicom)
    call t_startf ('ac_physics')
    call t_adj_detailf(+1)
    
    nstep = get_nstep()
    if( nstep >= 1 ) then
      do c = begchunk, endchunk
         t_chunk_in(:,c,:)  = phys_state(c)%t(:,:)
         q_chunk_in(:,c,:)  = phys_state(c)%q(:,:,1)
      enddo
    endif
!$OMP PARALLEL DO PRIVATE (C, NCOL, phys_buffer_chunk)

    do c=begchunk,endchunk
       ncol = get_ncols_p(c)
       phys_buffer_chunk => pbuf_get_chunk(pbuf2d, c)
       !
       ! surface diagnostics for history files
       !
       call t_startf('diag_surf')
       call diag_surf(cam_in(c), cam_out(c), phys_state(c)%ps,trefmxav(1,c), trefmnav(1,c))
       call t_stopf('diag_surf')
       ! tphysac() 函数中封装了计算边界层数值结果的实际实现
       call tphysac(ztodt, cam_in(c),  &
            sgh(1,c), sgh30(1,c), cam_out(c),                              &
            phys_state(c), phys_tend(c), phys_buffer_chunk,&
            fsds(1,c))
    end do                    ! Chunk loop

    call t_adj_detailf(-1)
    call t_stopf('ac_physics')
    if( nstep >= 1 ) then ! changed by Han Yilun 2021-02-07
        do c = begchunk, endchunk
            dT_chunk_in(:,c,:)  = (phys_state(c)%t(:,:) - t_chunk_in(:,c,:))/ztodt*cpair
            dqv_chunk_in(:,c,:) = (phys_state(c)%q(:,:,1) - q_chunk_in(:,c,:))/ztodt
            call outfld('stend_ac', dT_chunk_in(:,c,:),   pcols, c)
            call outfld('qtend_ac', dqv_chunk_in(:,c,:),  pcols, c)
        enddo
    endif
#ifdef TRACER_CHECK
    call gmean_mass ('after tphysac FV:WET)', phys_state)
#endif

    call t_startf ('carma_accumulate_stats')
    call carma_accumulate_stats()
    call t_stopf ('carma_accumulate_stats')

    call t_startf ('physpkg_st2')
    call pbuf_deallocate(pbuf2d, 'physpkg')

    call pbuf_update_tim_idx()
    call diag_deallocate()
    call t_stopf ('physpkg_st2')

end subroutine phys_run2

  !
  !----------------------------------------------------------------------- 
  !

subroutine phys_final( phys_state, phys_tend, pbuf2d )
    use physics_buffer, only : physics_buffer_desc, pbuf_deallocate
    use chemistry, only : chem_final
    use carma_intr, only : carma_final
    !----------------------------------------------------------------------- 
    ! 
    ! Purpose: 
    ! Finalization of physics package
    ! 
    !-----------------------------------------------------------------------
    ! Input/output arguments
    type(physics_state), pointer :: phys_state(:)
    type(physics_tend ), pointer :: phys_tend(:)
    type(physics_buffer_desc), pointer :: pbuf2d(:,:)

    if(associated(pbuf2d)) then
       call pbuf_deallocate(pbuf2d,'global')
       deallocate(pbuf2d)
    end if
    deallocate(phys_state)
    deallocate(phys_tend)
    call chem_final
    call carma_final

end subroutine phys_final

! 物理参数化中边界层的具体实现, 可能需要进一步研究
subroutine tphysac (ztodt,   cam_in,                &
                    sgh,     sgh30,                 &
                    cam_out, state,  tend,   pbuf,  &
                    fsds    )
    !----------------------------------------------------------------------- 
    ! 
    ! Purpose: 
    ! Tendency physics after coupling to land, sea, and ice models.
    ! Computes the following:
    !   o Radon surface flux and decay (optional)
    !   o Vertical diffusion and planetary boundary layer
    !   o Multiple gravity wave drag
    ! 
    ! Method: 
    ! <Describe the algorithm(s) used in the routine.> 
    ! <Also include any applicable external references.> 
    ! 
    ! Author: CCM1, CMS Contact: J. Truesdale
    ! 
    !-----------------------------------------------------------------------
    use physics_buffer, only: physics_buffer_desc, pbuf_set_field, pbuf_get_index, pbuf_get_field, pbuf_old_tim_idx
    use shr_kind_mod,       only: r8 => shr_kind_r8
    use chemistry,          only: chem_is_active, chem_timestep_tend
    use cam_diagnostics,    only: diag_phys_tend_writeout
    use gw_drag,            only: gw_intr
    use vertical_diffusion, only: vertical_diffusion_tend
    use rayleigh_friction,  only: rayleigh_friction_tend
    use constituents,       only: cnst_get_ind
    use physics_types,      only: physics_state, physics_tend, physics_ptend, physics_update,    &
         physics_ptend_init, physics_dme_adjust, set_dry_to_wet
    use majorsp_diffusion,  only: mspd_intr  ! WACCM-X major diffusion
    use ionosphere,         only: ionos_intr ! WACCM-X ionosphere
    use phys_control,       only: phys_getopts
    use tracers,            only: tracers_timestep_tend
    use aoa_tracers,        only: aoa_tracers_timestep_tend
    use physconst,          only: rhoh2o, latvap,latice
    use aerosol_intr,       only: aerosol_emis_intr, aerosol_drydep_intr
    use carma_intr,         only: carma_emission_tend, carma_timestep_tend
    use carma_flags_mod,    only: carma_do_aerosol
    use check_energy,       only: check_energy_chng
    use check_energy,       only: check_tracers_data, check_tracers_init, check_tracers_chng
    use time_manager,       only: get_nstep
    use abortutils,         only: endrun
    use dycore,             only: dycore_is
    use cam_control_mod,    only: aqua_planet 
    use mo_gas_phase_chemdr,only: map2chm
    use clybry_fam,         only: clybry_fam_set
#if ( defined WACCM_PHYS )
    use charge_neutrality,  only: charge_fix
    use iondrag,            only: iondrag_calc, do_waccm_ions
    use qbo,                only: qbo_relax
#endif
    use clubb_intr,         only: clubb_surface
    use perf_mod
    use phys_control,       only: phys_do_flux_avg, waccmx_is
    use flux_avg,           only: flux_avg_run

    implicit none

    !
    ! Arguments
    !
    real(r8), intent(in) :: ztodt                  ! Two times model timestep (2 delta-t)
    real(r8), intent(in) :: fsds(pcols)            ! down solar flux
    real(r8), intent(in) :: sgh(pcols)             ! Std. deviation of orography for gwd
    real(r8), intent(in) :: sgh30(pcols)           ! Std. deviation of 30s orography for tms

    type(cam_in_t),      intent(inout) :: cam_in
    type(cam_out_t),     intent(inout) :: cam_out
    type(physics_state), intent(inout) :: state
    type(physics_tend ), intent(inout) :: tend
    type(physics_buffer_desc), pointer :: pbuf(:)


    type(check_tracers_data):: tracerint             ! tracer mass integrals and cummulative boundary fluxes

    !
    !---------------------------Local workspace-----------------------------
    !
    type(physics_ptend)     :: ptend               ! indivdual parameterization tendencies

    integer  :: nstep                              ! current timestep number
    real(r8) :: zero(pcols)                        ! array of zeros

    integer :: lchnk                                ! chunk identifier
    integer :: ncol                                 ! number of atmospheric columns
    integer i,k,m                 ! Longitude, level indices
    integer :: yr, mon, day, tod       ! components of a date
    integer :: ixcldice, ixcldliq      ! constituent indices for cloud liquid and ice water.

    logical :: labort                            ! abort flag

    real(r8) tvm(pcols,pver)           ! virtual temperature
    real(r8) prect(pcols)              ! total precipitation
    real(r8) surfric(pcols)            ! surface friction velocity
    real(r8) obklen(pcols)             ! Obukhov length
    real(r8) :: fh2o(pcols)            ! h2o flux to balance source from methane chemistry
    real(r8) :: tmp_q     (pcols,pver) ! tmp space
    real(r8) :: tmp_cldliq(pcols,pver) ! tmp space
    real(r8) :: tmp_cldice(pcols,pver) ! tmp space
    real(r8) :: tmp_t     (pcols,pver) ! tmp space

    ! physics buffer fields for total energy and mass adjustment
    integer itim, ifld

    real(r8), pointer, dimension(:,:) :: tini
    real(r8), pointer, dimension(:,:) :: cld
    real(r8), pointer, dimension(:,:) :: qini
    real(r8), pointer, dimension(:,:) :: cldliqini
    real(r8), pointer, dimension(:,:) :: cldiceini
    real(r8), pointer, dimension(:,:) :: dtcore
    real(r8), pointer, dimension(:,:) :: ast     ! relative humidity cloud fraction 

    logical :: do_clubb_sgs 
    !
    !-----------------------------------------------------------------------
    !
    lchnk = state%lchnk
    ncol  = state%ncol

    nstep = get_nstep()
    
    call phys_getopts(do_clubb_sgs_out=do_clubb_sgs)

    ! Adjust the surface fluxes to reduce instabilities in near sfc layer
    if (phys_do_flux_avg()) then 
       call flux_avg_run(state, cam_in,  pbuf, nstep, ztodt)
    endif

    call t_startf('tphysac_init')
    ! Associate pointers with physics buffer fields
    itim = pbuf_old_tim_idx()


    ifld = pbuf_get_index('DTCORE')
    call pbuf_get_field(pbuf, ifld, dtcore, start=(/1,1,itim/), kount=(/pcols,pver,1/) )

    call pbuf_get_field(pbuf, tini_idx, tini)
    call pbuf_get_field(pbuf, qini_idx, qini)
    call pbuf_get_field(pbuf, cldliqini_idx, cldliqini)
    call pbuf_get_field(pbuf, cldiceini_idx, cldiceini)

    ifld = pbuf_get_index('CLD')
    call pbuf_get_field(pbuf, ifld, cld, start=(/1,1,itim/),kount=(/pcols,pver,1/))

    ifld = pbuf_get_index('AST')
    call pbuf_get_field(pbuf, ifld, ast, start=(/1,1,itim/), kount=(/pcols,pver,1/) )

    !
    ! accumulate fluxes into net flux array for spectral dycores
    ! jrm Include latent heat of fusion for snow
    !
    do i=1,ncol
       tend%flx_net(i) = tend%flx_net(i) + cam_in%shf(i) + (cam_out%precc(i) &
            + cam_out%precl(i))*latvap*rhoh2o &
            + (cam_out%precsc(i) + cam_out%precsl(i))*latice*rhoh2o
    end do

    ! Initialize parameterization tendency structure

    call physics_ptend_init(ptend)

    ! emission of aerosols at surface
    call aerosol_emis_intr (state, ptend, cam_in, ztodt)
    call physics_update (state, tend, ptend, ztodt)

    ! carma emissions
    call carma_emission_tend (state, ptend, cam_in, ztodt)
    call physics_update (state, tend, ptend, ztodt)

    ! get nstep and zero array for energy checker
    zero = 0._r8
    nstep = get_nstep()
    call check_tracers_init(state, tracerint)

    ! Check if latent heat flux exceeds the total moisture content of the
    ! lowest model layer, thereby creating negative moisture.

    call qneg4('TPHYSAC '       ,lchnk               ,ncol  ,ztodt ,               &
         state%q(1,pver,1),state%rpdel(1,pver) ,cam_in%shf ,         &
         cam_in%lhf , cam_in%cflx )

    call t_stopf('tphysac_init')
    !===================================================
    ! Source/sink terms for advected tracers.
    !===================================================
    call t_startf('adv_tracer_src_snk')
    ! Test tracers

    call tracers_timestep_tend(state, ptend, cam_in%cflx, cam_in%landfrac, ztodt)      
    call physics_update (state, tend, ptend, ztodt)
    call check_tracers_chng(state, tracerint, "tracers_timestep_tend", nstep, ztodt,   &
         cam_in%cflx)

    call aoa_tracers_timestep_tend(state, ptend, cam_in%cflx, cam_in%landfrac, ztodt)      
    call physics_update (state, tend, ptend, ztodt)
    call check_tracers_chng(state, tracerint, "aoa_tracers_timestep_tend", nstep, ztodt,   &
         cam_in%cflx)

    ! Chemistry calculation
    if (chem_is_active()) then
       call chem_timestep_tend(state, ptend, cam_in, cam_out, ztodt, &
            pbuf,  fh2o, fsds)

       call physics_update (state, tend, ptend, ztodt)
       call check_energy_chng(state, tend, "chem", nstep, ztodt, fh2o, zero, zero, zero)
       call check_tracers_chng(state, tracerint, "chem_timestep_tend", nstep, ztodt, &
            cam_in%cflx)
    end if
    call t_stopf('adv_tracer_src_snk')

    !===================================================
    ! Vertical diffusion/pbl calculation
    ! Call vertical diffusion code (pbl, free atmosphere and molecular)
    !===================================================

    ! If CLUBB is called, do not call vertical diffusion, but obukov length and
    !   surface friction velocity still need to be computed.  In addition, 
    !   surface fluxes need to be updated here for constituents 
    if (do_clubb_sgs) then

       call clubb_surface ( state, ptend, ztodt, cam_in, surfric, obklen)
       
       ! Update surface flux constituents 
       call physics_update (state, tend, ptend, ztodt)

    else

       call t_startf('vertical_diffusion_tend')
       call vertical_diffusion_tend(ztodt, state,   cam_in%wsx,  cam_in%wsy,                     &
                                    cam_in%shf,     cam_in%cflx, surfric,    obklen, ptend, ast, &
                                    cam_in%ocnfrac, cam_in%landfrac,                             &
                                    sgh30, pbuf)

    !------------------------------------------
    ! Call major diffusion for extended model
    !------------------------------------------
    if ( waccmx_is('ionosphere') .or. waccmx_is('neutral') ) then
       call mspd_intr (ztodt    ,state    ,ptend)
    endif

       call physics_update (state, tend, ptend, ztodt)
       call t_stopf ('vertical_diffusion_tend')
    
    endif


    !===================================================
    ! Rayleigh friction calculation
    !===================================================
    call t_startf('rayleigh_friction')
    call rayleigh_friction_tend( ztodt, state, ptend)
    call physics_update (state, tend, ptend, ztodt)
    call t_stopf('rayleigh_friction')

    if (do_clubb_sgs) then
      call check_energy_chng(state, tend, "vdiff", nstep, ztodt, zero, zero, zero, zero)
    else
      call check_energy_chng(state, tend, "vdiff", nstep, ztodt, cam_in%cflx(:,1), zero, &
           zero, cam_in%shf)
    endif
    
    call check_tracers_chng(state, tracerint, "vdiff", nstep, ztodt, cam_in%cflx)

    !  aerosol dry deposition processes
    call t_startf('aero_drydep')
    call aerosol_drydep_intr (state, ptend, cam_in, cam_out, ztodt,  &
         fsds, obklen, surfric, prect, pbuf)
    call physics_update (state, tend, ptend, ztodt)
    call t_stopf('aero_drydep')

   ! CARMA microphysics
   !
   ! NOTE: This does both the timestep_tend for CARMA aerosols as well as doing the dry
   ! deposition for CARMA aerosols. It needs to follow vertical_diffusion_tend, so that
   ! obklen and surfric have been calculated. It needs to follow aerosol_drydep_intr, so
   ! that cam_out%xxxdryxxx fields have already been set for CAM aerosols and cam_out
   ! can be added to for CARMA aerosols.
   if (carma_do_aerosol) then
     call t_startf('carma_timestep_tend')
     call carma_timestep_tend(state, cam_in, cam_out, ptend, ztodt, pbuf, obklen=obklen, ustar=surfric)
     call physics_update (state, tend, ptend, ztodt)
   
     call check_energy_chng(state, tend, "carma_tend", nstep, ztodt, zero, zero, zero, zero)
     call t_stopf('carma_timestep_tend')
   end if


#if ( defined WACCM_PHYS )
    !---------------------------------------------------------------------------------
    !	... enforce charge neutrality
    !---------------------------------------------------------------------------------
    call charge_fix( ncol, state%q(:,:,:) )
#endif
    !===================================================
    ! Gravity wave drag
    !===================================================
    call t_startf('gw_intr')

    call gw_intr(state, sgh, pbuf, ztodt, ptend, cam_in%landfrac)

    call physics_update (state, tend, ptend, ztodt)
    ! Check energy integrals
    call check_energy_chng(state, tend, "gwdrag", nstep, ztodt, zero, zero, zero, zero)
    call t_stopf('gw_intr')

#if ( defined WACCM_PHYS )

    ! QBO relaxation
    call qbo_relax(state,ptend,state%uzm)
    call physics_update (state, tend, ptend, ztodt)
    ! Check energy integrals
    call check_energy_chng(state, tend, "qborelax", nstep, ztodt, zero, zero, zero, zero)
    ! Ion drag calculation
    call t_startf ( 'iondrag' )

    if ( do_waccm_ions ) then
       call iondrag_calc( lchnk, ncol, state, ptend, pbuf,  ztodt )
    else
       call iondrag_calc( lchnk, ncol, state, ptend)
    endif
    !----------------------------------------------------------------------------
    ! Call ionosphere routines for extended model if mode is set to ionosphere
    !----------------------------------------------------------------------------
    if( waccmx_is('ionosphere') ) then
       call ionos_intr(state, ptend, pbuf, ztodt)
    endif

    call physics_update (state, tend, ptend, ztodt)
    ! Check energy integrals
    call check_energy_chng(state, tend, "iondrag", nstep, ztodt, zero, zero, zero, zero)
    call t_stopf  ( 'iondrag' )

#endif

    call physics_update (state, tend, ptend, ztodt)


    !-------------- Energy budget checks vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

    call pbuf_set_field(pbuf, teout_idx, state%te_cur, (/1,itim/),(/pcols,1/))       


    ! store dse after tphysac in buffer
    do k = 1,pver
       dtcore(:ncol,k) = state%s(:ncol,k)
    end do

    !*** BAB's FV heating kludge *** apply the heating as temperature tendency.
    !*** BAB's FV heating kludge *** modify the temperature in the state structure
    tmp_t(:ncol,:pver) = state%t(:ncol,:pver)
    state%t(:ncol,:pver) = tini(:ncol,:pver) + ztodt*tend%dtdt(:ncol,:pver)

    !
    ! FV: convert dry-type mixing ratios to moist here because physics_dme_adjust
    !     assumes moist. This is done in p_d_coupling for other dynamics. Bundy, Feb 2004.


    if ( dycore_is('LR') .or. dycore_is('HOMME')) call set_dry_to_wet(state)    ! Physics had dry, dynamics wants moist


    ! Scale dry mass and energy (does nothing if dycore is EUL or SLD)
    call cnst_get_ind('CLDLIQ', ixcldliq)
    call cnst_get_ind('CLDICE', ixcldice)
    tmp_q     (:ncol,:pver) = state%q(:ncol,:pver,1)
    tmp_cldliq(:ncol,:pver) = state%q(:ncol,:pver,ixcldliq)
    tmp_cldice(:ncol,:pver) = state%q(:ncol,:pver,ixcldice)
    call physics_dme_adjust(state, tend, qini, ztodt)
!!!   REMOVE THIS CALL, SINCE ONLY Q IS BEING ADJUSTED. WON'T BALANCE ENERGY. TE IS SAVED BEFORE THIS
!!!   call check_energy_chng(state, tend, "drymass", nstep, ztodt, zero, zero, zero, zero)

    !-------------- Energy budget checks ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    if (aqua_planet) then
       labort = .false.
       do i=1,ncol
          if (cam_in%ocnfrac(i) /= 1._r8) labort = .true.
       end do
       if (labort) then
          call endrun ('TPHYSAC error:  grid contains non-ocean point')
       endif
    endif


    call diag_phys_tend_writeout (state, pbuf,  tend, ztodt, tmp_q, tmp_cldliq, tmp_cldice, &
         tmp_t, qini, cldliqini, cldiceini)

    call clybry_fam_set( ncol, lchnk, map2chm, state%q, pbuf )

end subroutine tphysac

subroutine tphysbc(ztodt,                                    &
                   fsns,  fsnt,    flns,    flnt,    state,  &
                   tend,  pbuf,    fsds,    landm,           &
                   sgh30, cam_out, cam_in,                   &
                   dT_in, dqv_in,  cp_in,  flns_in, flnt_in, fsns_in, fsnt_in, & ! NNCAM customized input
                   sols_in, soll_in, solsd_in, solld_in, fsds_in) ! NNCAM customized input
    !----------------------------------------------------------------------- 
    ! 
    ! Purpose: 
    ! Evaluate and apply physical processes that are calculated BEFORE 
    ! coupling to land, sea, and ice models.  
    !
    ! Processes currently included are: 
    ! dry adjustment, moist convection, stratiform, wet deposition, radiation  !!! NNCAM 替代了 moist convection, stratiform, radiation 这三个过程 !!!
    !
    ! Pass surface fields for separate surface flux calculations
    ! Dump appropriate fields to history file.
    ! 
    ! Method: 
    !
    ! Each parameterization should be implemented with this sequence of calls:
    !  1)  Call physics interface
    !  2)  Check energy
    !  3)  Call physics_update
    ! See Interface to Column Physics and Chemistry Packages 
    !   http://www.ccsm.ucar.edu/models/atm-cam/docs/phys-interface/index.html
    ! 
    ! Author: CCM1, CMS Contact: J. Truesdale
    !         modified by A. Gettelman and C. Craig Nov 2010 to separate micro/macro physics
    ! 
    !-----------------------------------------------------------------------

    use physics_buffer,          only : physics_buffer_desc, pbuf_get_field
    use physics_buffer,          only : pbuf_get_index, pbuf_old_tim_idx, pbuf_times
    use shr_kind_mod,    only: r8 => shr_kind_r8

    use stratiform,      only: stratiform_tend
    use phys_control,    only: phys_getopts
    use microp_driver,   only: microp_driver_tend
    use macrop_driver,   only: macrop_driver_tend
    use physics_types,   only: physics_state, physics_tend, physics_ptend, physics_update, physics_ptend_init
    use cam_diagnostics, only: diag_conv_tend_ini, diag_phys_writeout, diag_conv, diag_export, diag_state_b4_phys_write
    use cam_history,     only: outfld
    use physconst,       only: cpair, latvap, gravit
    use constituents,    only: pcnst, qmin, cnst_get_ind
    use convect_deep,    only: convect_deep_tend, convect_deep_tend_2, deep_scheme_does_scav_trans
    use time_manager,    only: is_first_step, get_nstep
    use convect_shallow, only: convect_shallow_tend
    use check_energy,    only: check_energy_chng, check_energy_fix
    use check_energy,    only: check_tracers_data, check_tracers_init, check_tracers_chng
    use dycore,          only: dycore_is
    use aerosol_intr,    only: aerosol_wet_intr
    use carma_intr,      only: carma_wetdep_tend, carma_timestep_tend
    use carma_flags_mod, only: carma_do_detrain, carma_do_cldice, carma_do_cldliq
    use radiation,       only: radiation_tend
    use cloud_diagnostics, only: cloud_diagnostics_calc
    use perf_mod
#ifdef MODAL_AERO
    use modal_aero_data, only: qneg3_worst_thresh_amode
#endif
    use mo_gas_phase_chemdr,only: map2chm
    use clybry_fam,         only: clybry_fam_adj
    use clubb_intr,      only: clubb_tend_cam
    use sslt_rebin,      only: sslt_rebin_adv
    use tropopause,      only: tropopause_output
    use crm_physics,     only: crm_physics_tend, crm_save_state_tend
    use phys_control,    only: phys_getopts

    implicit none

    !
    ! Arguments
    !
    real(r8), intent(in) :: ztodt                          ! 2 delta t (model time increment)
    real(r8), intent(inout) :: fsns(pcols)                   ! Surface solar absorbed flux
    real(r8), intent(inout) :: fsnt(pcols)                   ! Net column abs solar flux at model top
    real(r8), intent(inout) :: flns(pcols)                   ! Srf longwave cooling (up-down) flux
    real(r8), intent(inout) :: flnt(pcols)                   ! Net outgoing lw flux at model top
    real(r8), intent(inout) :: fsds(pcols)                   ! Surface solar down flux
    real(r8), intent(in) :: landm(pcols)                   ! land fraction ramp
    real(r8), intent(in) :: sgh30(pcols)                   ! Std. deviation of 30 s orography for tms

    type(physics_state), intent(inout) :: state
    type(physics_tend ), intent(inout) :: tend
    type(physics_buffer_desc), pointer :: pbuf(:)

    type(cam_out_t),     intent(inout) :: cam_out
    type(cam_in_t),      intent(in)    :: cam_in


    !
    !---------------------------Local workspace-----------------------------
    !

    type(physics_ptend)   :: ptend            ! indivdual parameterization tendencies

    integer :: nstep                          ! current timestep number
    integer      lat(pcols)                   ! current latitudes(indices)
    integer      lon(pcols)                   ! current longtitudes(indices)

    real(r8) :: net_flx(pcols)

    real(r8) :: zdu(pcols,pver)               ! detraining mass flux from deep convection
    real(r8) :: cmfmc(pcols,pverp)            ! Convective mass flux--m sub c

    real(r8) cmfcme(pcols,pver)                ! cmf condensation - evaporation
    real(r8) cmfmc2(pcols,pverp)               ! Moist convection cloud mass flux
    real(r8) coszrs(pcols)                     ! Cosine solar zenith angle
    real(r8) dlf(pcols,pver)                   ! Detraining cld H20 from shallow + deep convections
    real(r8) dlf2(pcols,pver)                  ! Detraining cld H20 from shallow convections
    real(r8) pflx(pcols,pverp)                 ! Conv rain flux thru out btm of lev
    real(r8) rtdt                              ! 1./ztodt

    integer lchnk                              ! chunk identifier
    integer ncol                               ! number of atmospheric columns

    integer  i,k,m                             ! Longitude, level, constituent indices
    integer :: ixcldice, ixcldliq              ! constituent indices for cloud liquid and ice water.

    real(r8) dellow(pcols)                     ! delta p for bottom three levels of model
    real(r8) tavg(pcols)                       ! mass weighted average temperature for 

    ! physics buffer fields to compute tendencies for stratiform package
    integer itim, ifld
    real(r8), pointer, dimension(:,:) :: cld        ! cloud fraction


    ! physics buffer fields for total energy and mass adjustment
    real(r8), pointer, dimension(:  ) :: teout
    real(r8), pointer, dimension(:,:) :: tini
    real(r8), pointer, dimension(:,:) :: qini
    real(r8), pointer, dimension(:,:) :: cldliqini
    real(r8), pointer, dimension(:,:) :: cldiceini
    real(r8), pointer, dimension(:,:) :: dtcore

    real(r8), pointer, dimension(:,:,:) :: fracis  ! fraction of transported species that are insoluble

    ! convective precipitation variables
    real(r8),pointer :: prec_dp(:)                ! total precipitation from ZM convection
    real(r8),pointer :: snow_dp(:)                ! snow from ZM convection
    real(r8),pointer :: prec_sh(:)                ! total precipitation from Hack convection
    real(r8),pointer :: snow_sh(:)                ! snow from Hack convection

    ! carma precipitation variables
    real(r8) :: prec_sed_carma(pcols)          ! total precip from cloud sedimentation (CARMA)
    real(r8) :: snow_sed_carma(pcols)          ! snow from cloud ice sedimentation (CARMA)

    ! stratiform precipitation variables
    real(r8),pointer :: prec_str(:)     ! sfc flux of precip from stratiform (m/s)
    real(r8),pointer :: snow_str(:)     ! sfc flux of snow from stratiform   (m/s)
    real(r8),pointer :: prec_pcw(:)     ! total precip from prognostic cloud scheme
    real(r8),pointer :: snow_pcw(:)     ! snow from prognostic cloud scheme
    real(r8),pointer :: prec_sed(:)     ! total precip from cloud sedimentation
    real(r8),pointer :: snow_sed(:)     ! snow from cloud ice sedimentation

    ! energy checking variables
    real(r8) :: zero(pcols)                    ! array of zeros
    real(r8) :: rliq(pcols)                    ! vertical integral of liquid not yet in q(ixcldliq)
    real(r8) :: rliq2(pcols)                   ! vertical integral of liquid from shallow scheme
    real(r8) :: det_s  (pcols)                 ! vertical integral of detrained static energy from ice
    real(r8) :: det_ice(pcols)                 ! vertical integral of detrained ice
    real(r8) :: flx_cnd(pcols)
    real(r8) :: flx_heat(pcols)
    type(check_tracers_data):: tracerint             ! energy integrals and cummulative boundary fluxes
    real(r8) :: zero_tracers(pcols,pcnst)

    ! nn-crm input
    real(r8) dT_in(pcols,pver)  
    real(r8) dqv_in(pcols,pver)  
    real(r8) cp_in(pcols)  
    real(r8) flns_in(pcols)  
    real(r8) flnt_in(pcols)  
    real(r8) fsns_in(pcols)  
    real(r8) fsnt_in(pcols)  
    real(r8) sols_in(pcols)  
    real(r8) soll_in(pcols)  
    real(r8) solsd_in(pcols)  
    real(r8) solld_in(pcols)  
    real(r8) fsds_in(pcols)  

    real(r8):: t_before(pcols,pver), q_before(pcols,pver)
    real(r8), pointer :: flnshist(:), flnthist(:), fsnshist(:),fsnthist(:),q_hist(:,:),t_hist(:,:)
    real(r8):: t0(pcols,pver),q0(pcols,pver)
    real(r8):: spdq_res(pcols,pver), spdt_res(pcols,pver), cp_temp(pcols)
    real(r8):: qvlowlim=1e-12

    type(physics_state) :: state_res
    type(physics_tend ) :: tend_res
    type(physics_ptend) :: ptend_res

    !++ debug code to be removed after PBL scheme validation
    integer :: kmx
    !-- debug code to be removed after PBL scheme validation

    real(r8)  :: cmeliq(pcols,pver)                      ! Rate of cond-evap of liq within the cloud

    !  pass macro to micro

    character(len=16) :: microp_scheme 
    character(len=16) :: macrop_scheme
    logical           :: use_SPCAM
    character(len=16) :: SPCAM_microp_scheme

    ! !++ Yilun Han 2018
    ! real(r8):: t_before(pcols,pver),q_before(pcols,pver)
    ! real(r8):: t0(pcols,pver),q0(pcols,pver)
    ! !--

    call phys_getopts( microp_scheme_out       = microp_scheme )
    call phys_getopts( macrop_scheme_out       = macrop_scheme )
    call phys_getopts( use_SPCAM_out           = use_SPCAM )
    call phys_getopts( SPCAM_microp_scheme_out = SPCAM_microp_scheme)
    
    !-----------------------------------------------------------------------
    call t_startf('bc_init')

    zero = 0._r8
    zero_tracers(:,:) = 0._r8

    lchnk = state%lchnk
    ncol  = state%ncol

    rtdt = 1._r8/ztodt

    nstep = get_nstep()

    ! !++ Yilun Han 2018
    ! if (nstep==0.or.nstep==90*72+1.or.nstep==(90+91)*72+1.or.nstep==(90+91+92)*72+1)then  
    !     !call outfld('divq_ls', state%q(:ncol,:pver,1)/ztodt , pcols, lchnk   )
    !     !call outfld('divt_ls', state%t(:ncol,:pver)/ztodt , pcols, lchnk   )
    ! elseif (nstep==365*72+1.or.nstep==(365+90)*72+1.or.nstep==(365+90+91)*72+1.or.nstep==(365+90+91+92)*72+1)then  
    !     !call outfld('divq_ls', state%q(:ncol,:pver,1)/ztodt , pcols, lchnk   )
    !     !call outfld('divt_ls', state%t(:ncol,:pver)/ztodt , pcols, lchnk   )
    ! elseif (nstep >= 1)then
    !     !call outfld('divq_ls', (state%q(:ncol,:pver,1)-state%q0(:ncol,:pver,1))/ztodt , pcols, lchnk   )
    !     !call outfld('divt_ls', (state%t(:ncol,:pver)-state%t0(:ncol,:pver))/ztodt , pcols, lchnk   )
    ! endif

    !--Yilun Han 2018

    ! Associate pointers with physics buffer fields
    itim = pbuf_old_tim_idx()
    ifld = pbuf_get_index('CLD')
    call pbuf_get_field(pbuf, ifld, cld, (/1,1,itim/),(/pcols,pver,1/))

    call pbuf_get_field(pbuf, teout_idx, teout, (/1,itim/), (/pcols,1/))

    call pbuf_get_field(pbuf, tini_idx, tini)
    call pbuf_get_field(pbuf, qini_idx, qini)
    call pbuf_get_field(pbuf, cldliqini_idx, cldliqini)
    call pbuf_get_field(pbuf, cldiceini_idx, cldiceini)

    ifld   =  pbuf_get_index('DTCORE')
    call pbuf_get_field(pbuf, ifld, dtcore, start=(/1,1,itim/), kount=(/pcols,pver,1/) )

    ifld    = pbuf_get_index('FRACIS')
    call pbuf_get_field(pbuf, ifld, fracis, start=(/1,1,1/), kount=(/pcols, pver, pcnst/)  )

    ! Set physics tendencies to 0
    tend %dTdt(:ncol,:pver)  = 0._r8
    tend %dudt(:ncol,:pver)  = 0._r8
    tend %dvdt(:ncol,:pver)  = 0._r8

    call physics_ptend_init (ptend) ! Initialize parameterization tendency structure
    !
    ! Make sure that input tracers are all positive (probably unnecessary)
    !

#ifdef MODAL_AERO
    call qneg3_modalx1( &
         'TPHYSBCb',lchnk  ,ncol    ,pcols   ,pver    , &
         1, pcnst, qmin  ,state%q, qneg3_worst_thresh_amode )
#else
    call qneg3('TPHYSBCb',lchnk  ,ncol    ,pcols   ,pver    , &
         1, pcnst, qmin  ,state%q )
#endif

    call clybry_fam_adj( ncol, lchnk, map2chm, state%q, pbuf )

    fracis (:ncol,:,1:pcnst) = 1._r8
    !
    ! Dump out "before physics" state
    !
    call diag_state_b4_phys_write (state)

    ! compute mass integrals of input tracers state
    call check_tracers_init(state, tracerint)

    call t_stopf('bc_init')

    !===================================================
    ! Global mean total energy fixer
    !===================================================
    call t_startf('energy_fixer')

    !*** BAB's FV heating kludge *** save the initial temperature
    tini(:ncol,:pver) = state%t(:ncol,:pver)
    if (dycore_is('LR')) then
       call check_energy_fix(state, ptend, nstep, flx_heat)
       call physics_update(state, tend, ptend, ztodt)
       call check_energy_chng(state, tend, "chkengyfix", nstep, ztodt, zero, zero, zero, flx_heat)
    end if
    ! Save state for convective tendency calculations.
    call diag_conv_tend_ini(state, pbuf)

    call cnst_get_ind('CLDLIQ', ixcldliq)
    call cnst_get_ind('CLDICE', ixcldice)
    qini     (:ncol,:pver) = state%q(:ncol,:pver,       1)
    cldliqini(:ncol,:pver) = state%q(:ncol,:pver,ixcldliq)
    cldiceini(:ncol,:pver) = state%q(:ncol,:pver,ixcldice)


    call outfld('TEOUT', teout       , pcols, lchnk   )
    call outfld('TEINP', state%te_ini, pcols, lchnk   )
    call outfld('TEFIX', state%te_cur, pcols, lchnk   )

    ! set and output the dse change due to dynpkg
    if( nstep > pbuf_times-1 ) then
       do k = 1,pver
          dtcore(:ncol,k) = (state%s(:ncol,k) - dtcore(:ncol,k))/(cpair*ztodt)
       end do
       call outfld( 'DTCORE', dtcore, pcols, lchnk )
    end if

    call t_stopf('energy_fixer')
    !
    !===================================================
    ! Dry adjustment
    ! This code block is not a good example of interfacing a parameterization
    !===================================================
    call t_startf('dry_adjustment')

    ! Copy state info for input to dadadj
    ! This is a kludge, so that dadadj does not have to be correctly reformulated in dry static energy

    ! ! 2020-11-30 test lchnk (wx)
    ! call mpi_comm_rank (mpicom, iam, ier) 
    ! if( nstep == 1 ) then 
    !   print*,"Processes ID: ",iam !," mpiint: ",mpiint," mpilog: ",mpilog
    !   stop
    ! end if
    ! ! end test (9 line codes add from here)

    ptend%s(:ncol,:pver)   = state%t(:ncol,:pver)
    ptend%q(:ncol,:pver,1) = state%q(:ncol,:pver,1)

    call dadadj(lchnk, ncol, state%pmid,  state%pint,  state%pdel,  &
                ptend%s, ptend%q(1,1,1))
    ptend%name  = 'dadadj'
    ptend%ls    = .TRUE.
    ptend%lq(1) = .TRUE.
    ptend%s(:ncol,:)   = (ptend%s(:ncol,:)   - state%t(:ncol,:)  )/ztodt * cpair
    ptend%q(:ncol,:,1) = (ptend%q(:ncol,:,1) - state%q(:ncol,:,1))/ztodt
    call physics_update (state, tend, ptend, ztodt)

    call t_stopf('dry_adjustment')

! Save the state and tend variables to overwrite conventional physics effects
! leter before calling the superparameterization. Conventional moist
! physics is allowed to compute tendencies due to conventional
! moist physics for diagnostics purposes. -Marat

    !++ Yilun Han 2018
        t_before=state%t(:,:)
        q_before=state%q(:,:,1)
        !call outfld('QL', state%q(:ncol,:,1), pcols, lchnk   )
        !call outfld('TL', state%t(:ncol,:), pcols, lchnk   )
    !-- Yilun Han 2018

    if (use_SPCAM) call crm_save_state_tend(state, tend, pbuf)
    ! if (use_NN_couple) call res_save_state_tend(state_res, state, tend_res, tend, pbuf)
    if (use_NN_couple) then
      state_res = state
      tend_res  = tend
    end if

    ! Wang Xin 2021-03-13 (实践中造成了相比 2021-03-11 更差的效果, 更差结果在 /temp_share/nncam-cases/nncam-couple/2021_03_13/atm/hist 中, 结论是不应该跳过 conventional physics )
    ! skip the conventional physics 2021-04-01 !!! 此段代码被注释 !!!
    ! if (use_NN_couple .and. nstep >= 0+2) then
      
      ! state%q(:,:,1) = dqv_in*ztodt + state%q(:,:,1)

      ! ! revise water vapor
      ! do i = 1, ncol
      !   do k = 1, pver
      !     if (state%q(i,k,1) < 0) state%q(i,k,1) = 1e-12
      !   end do
      ! end do

    ! else

    if (use_NN_couple .and. nstep >= 0+2) then ! Wang Xin 2022-12-03 - skip conventional physics End after 100/2 steps
    else
    !
    !===================================================
    ! Moist convection [will be false after 100/2 steps by Wang Xin on 2022-12-03]
    !===================================================
    call t_startf('moist_convection')
    !
    ! Since the PBL doesn't pass constituent perturbations, they
    ! are zeroed here for input to the moist convection routine
    !
    call t_startf ('convect_deep_tend')
    call convect_deep_tend(  &
         cmfmc,      cmfcme,             &
         dlf,        pflx,    zdu,       &
         rliq,    &
         ztodt,   &
         state,   ptend, cam_in%landfrac, pbuf) 
    call t_stopf('convect_deep_tend')

    call physics_update(state, tend, ptend, ztodt)

    call pbuf_get_field(pbuf, prec_dp_idx, prec_dp )
    call pbuf_get_field(pbuf, snow_dp_idx, snow_dp )
    call pbuf_get_field(pbuf, prec_sh_idx, prec_sh )
    call pbuf_get_field(pbuf, snow_sh_idx, snow_sh )
    call pbuf_get_field(pbuf, prec_str_idx, prec_str )
    call pbuf_get_field(pbuf, snow_str_idx, snow_str )
    call pbuf_get_field(pbuf, prec_sed_idx, prec_sed )
    call pbuf_get_field(pbuf, snow_sed_idx, snow_sed )

    ! Check energy integrals, including "reserved liquid"
    flx_cnd(:ncol) = prec_dp(:ncol) + rliq(:ncol)
    call check_energy_chng(state, tend, "convect_deep", nstep, ztodt, zero, flx_cnd, snow_dp, zero)

    !
    ! Call Hack (1994) convection scheme to deal with shallow/mid-level convection
    !
    call t_startf ('convect_shallow_tend')

    call convect_shallow_tend (ztodt   , cmfmc,  cmfmc2  ,&
         dlf        , dlf2   ,  rliq   , rliq2, & 
         state      , ptend  ,  pbuf)
    call t_stopf ('convect_shallow_tend')

    call physics_update (state, tend, ptend, ztodt)

    flx_cnd(:ncol) = prec_sh(:ncol) + rliq2(:ncol)
    call check_energy_chng(state, tend, "convect_shallow", nstep, ztodt, zero, flx_cnd, snow_sh, zero)

    call check_tracers_chng(state, tracerint, "convect_shallow", nstep, ztodt, zero_tracers)

    call t_stopf('moist_convection')

    ! Rebin the 4-bin version of sea salt into bins for coarse and accumulation
    ! modes that correspond to the available optics data.  This is only necessary
    ! for CAM-RT.  But it's done here so that the microphysics code which is called
    ! from the stratiform interface has access to the same aerosols as the radiation
    ! code.
    call sslt_rebin_adv(pbuf,  state)
    
    !===================================================
    ! Calculate tendencies from CARMA bin microphysics.
    !===================================================
    !
    ! If CARMA is doing detrainment, then on output, rliq no longer represents water reserved
    ! for detrainment, but instead represents potential snow fall. The mass and number of the
    ! snow are stored in the physics buffer and will be incorporated by the MG microphysics.
    !
    ! Currently CARMA cloud microphysics is only supported with the MG microphysics.
    call t_startf('carma_timestep_tend')

    if (carma_do_cldice .or. carma_do_cldliq) then
       call carma_timestep_tend(state, cam_in, cam_out, ptend, ztodt, pbuf, dlf=dlf, rliq=rliq, &
            prec_str=prec_str, snow_str=snow_str, prec_sed=prec_sed_carma, snow_sed=snow_sed_carma)
       call physics_update(state, tend, ptend, ztodt)

       ! Before the detrainment, the reserved condensate is all liquid, but if CARMA is doing
       ! detrainment, then the reserved condensate is snow.
       if (carma_do_detrain) then
          call check_energy_chng(state, tend, "carma_tend", nstep, ztodt, zero, prec_str+rliq, snow_str+rliq, zero)
       else
          call check_energy_chng(state, tend, "carma_tend", nstep, ztodt, zero, prec_str, snow_str, zero)
       end if
    end if

    call t_stopf('carma_timestep_tend')

    if( microp_scheme .eq. 'RK' ) then

       !===================================================
       ! Calculate stratiform tendencey (sedimentation, detrain, cloud fraction and microphysics )
       !===================================================
       call t_startf('stratiform_tend')

       call stratiform_tend(state, ptend, pbuf, ztodt, &
            cam_in%icefrac, cam_in%landfrac, cam_in%ocnfrac, &
            landm, cam_in%snowhland, & ! sediment
            dlf, dlf2, & ! detrain
            rliq  , & ! check energy after detrain
            cmfmc,   cmfmc2, &
            cam_in%ts,      cam_in%sst,        zdu)

       call physics_update (state, tend, ptend, ztodt)
       call check_energy_chng(state, tend, "cldwat_tend", nstep, ztodt, zero, prec_str, snow_str, zero)

       call t_stopf('stratiform_tend')

    elseif( microp_scheme .eq. 'MG' ) then

       !===================================================
       ! Calculate macrophysical tendencey (sedimentation, detrain, cloud fraction)
       !===================================================

       call t_startf('macrop_tend')

       ! don't call Park macrophysics if CLUBB is called
       if (macrop_scheme .ne. 'CLUBB_SGS') then

          call macrop_driver_tend(state, ptend, ztodt, &
               cam_in%landfrac, cam_in%ocnfrac, &
               cam_in%snowhland, & ! sediment
               dlf, dlf2, & ! detrain
               cmfmc,   cmfmc2, &
               cam_in%ts,      cam_in%sst, zdu,  pbuf, &
               cmeliq, det_s, det_ice)

          !  Since we "added" the reserved liquid back in this routine, we need 
	  !    to account for it in the energy checker
          flx_cnd(:ncol) = -1._r8*rliq(:ncol) 
	  flx_heat(:ncol) = det_s(:ncol)
          
          call physics_update (state, tend, ptend, ztodt)
          call check_energy_chng(state, tend, "macrop_tend", nstep, ztodt, zero, flx_cnd, det_ice, flx_heat)
       
       else ! Calculate CLUBB macrophysics

          ! =====================================================
          !    CLUBB call (PBL, shallow convection, macrophysics)
          ! =====================================================  
   
          call clubb_tend_cam(state,ptend,pbuf,1.0_r8*ztodt,&
             cmfmc, cmfmc2, cam_in, sgh30, dlf, det_s, det_ice)

          !  Since we "added" the reserved liquid back in this routine, we need 
	  !    to account for it in the energy checker
          flx_cnd(:ncol) = -1._r8*rliq(:ncol) 
	  flx_heat(:ncol) = cam_in%shf(:ncol) + det_s(:ncol)

          !    Update physics tendencies and copy state to state_eq, because that is 
          !      input for microphysics              
          call physics_update (state, tend, ptend, ztodt)
          call check_energy_chng(state, tend, "clubb_tend", nstep, ztodt, cam_in%lhf/latvap, flx_cnd, det_ice, flx_heat)
          call physics_ptend_init(ptend)
 
       endif 

       call t_stopf('macrop_tend') 

       !===================================================
       ! Calculate cloud microphysics 
       !===================================================

       call t_startf('microp_tend')

       call microp_driver_tend( &
            state, ptend, ztodt, pbuf, cmeliq)

       call physics_update (state, tend, ptend, ztodt)
       call check_energy_chng(state, tend, "microp_tend", nstep, ztodt, zero, prec_str, snow_str, zero)

       call t_stopf('microp_tend')

    endif

    ! Add the precipitation from CARMA to the precipitation from stratiform.
    if (carma_do_cldice .or. carma_do_cldliq) then
       prec_sed(:ncol) = prec_sed(:ncol) + prec_sed_carma(:ncol)
       snow_sed(:ncol) = snow_sed(:ncol) + snow_sed_carma(:ncol)
    end if

    endif ! Wang Xin 2022-12-03 - skip conventional physics End 

    if (use_NN_couple .and. nstep >= 0+2) then ! 自从 8688 + 1 步 (1998-07-01) 正式开始运行 NNCAM, 即此后每一步都跳过 SPCAM

    else 
    
      if (use_SPCAM) then
        call crm_physics_tend(ztodt, state, tend, ptend, pbuf, dlf, cam_in, cam_out)
      endif
    
    endif

    !++ Yilun Han 2018

     !   call outfld('dq_crm', (state%q(:ncol,:pver,1) - q_before(:ncol,:pver))/ztodt , pcols, lchnk   )
     !   call outfld('ds_crm', (state%t(:ncol,:pver) - t_before(:ncol,:pver))*cpair/ztodt , pcols, lchnk   )
     !   call outfld('Qc', state%q(:ncol,:pver,ixcldliq) , pcols, lchnk   )
     !   call outfld('Qi', state%q(:ncol,:pver,ixcldice) , pcols, lchnk   )

    !-- Yilun Han 2018

   if(use_SPCAM .and. SPCAM_microp_scheme .eq. 'm2005') then 
     ! As ECPP is not linked with the sam1mom yet, conventional convective transport
     ! and wet savenging are still needed for sam1mom to drive the BAM aerosol treatment

    else if ( .not. deep_scheme_does_scav_trans() ) then

       !===================================================
       !  Aerosol wet chemistry determines scavenging fractions, and transformations
       !
       !
       !  Then do convective transport of all trace species except water vapor and
       !     cloud liquid and ice (we needed to do the scavenging first
       !     to determine the interstitial fraction) 
       !===================================================

       call t_startf('bc_aerosols')
       call aerosol_wet_intr (state, ptend, ztodt, pbuf,  cam_out, dlf)
       call physics_update (state, tend, ptend, ztodt)

       ! CARMA wet deposition
       !
       ! NOTE: It needs to follow aerosol_drydep_intr, so that cam_out%xxxwetxxx
       ! fields have already been set for CAM aerosols and cam_out can be added
       ! to for CARMA aerosols.
       call t_startf ('carma_wetdep_tend')
       call carma_wetdep_tend(state, ptend, ztodt, pbuf, dlf, cam_out)
       call physics_update(state, tend, ptend, ztodt)
       call t_stopf ('carma_wetdep_tend')

       call t_startf ('convect_deep_tend2')
       call convect_deep_tend_2( state,   ptend,  ztodt,  pbuf ) 
       call t_stopf ('convect_deep_tend2')

       call physics_update (state, tend, ptend, ztodt)

       ! check tracer integrals
       call check_tracers_chng(state, tracerint, "cmfmca", nstep, ztodt, ptend%cflx_srf)

       call t_stopf('bc_aerosols')

   endif

    !===================================================
    ! Moist physical parameteriztions complete: 
    ! send dynamical variables, and derived variables to history file
    !===================================================

    ! call t_startf('bc_history_write')
    ! call diag_phys_writeout(state, cam_out%psl)
    ! call diag_conv(state, ztodt, pbuf)

    ! call t_stopf('bc_history_write')

    !===================================================
    ! Write cloud diagnostics on history file
    !===================================================

    call t_startf('bc_cld_diag_history_write')

    call cloud_diagnostics_calc(state, pbuf)

    call t_stopf('bc_cld_diag_history_write')

    !===================================================
    ! Radiation computations
    !===================================================
    call t_startf('radiation')

    call radiation_tend(state, ptend, pbuf, &
                        cam_out, cam_in,    & ! 在 NNCAM 中, cam_out 中有几个变量没有被 DNN 所替代，因为 SPCAM 的辐射过程被关闭，所以这些值需要通过传统的参数化方案(辐射过程)计算 
                        cam_in%landfrac, landm, cam_in%icefrac, cam_in%snowhland, &
                        fsns, fsnt, flns, flnt,  &
                        fsds, net_flx) ! net_flx 可以通过 fsns, fsnt, flns, flnt 计算，NNCAM 的 DNN 替代了计算 fsns, fsnt, flns, flnt 这四个变量的过程，
                                       ! fsds 通过 fsns 计算得到，计算过程比较简单。需要注意的是计算 fsds 的过程并没有被 DNN 替代。

    ! Set net flux used by spectral dycores
    do i = 1, ncol
       tend%flx_net(i) = net_flx(i)
    end do

    ! !++ Yilun Han 2018
    !     call outfld('FLNS', flns , pcols, lchnk   )
    !     call outfld('FLNT', flnt , pcols, lchnk   )
    !     call outfld('FSNS', fsns , pcols, lchnk   )
    !     call outfld('FSNT', fsnt , pcols, lchnk   )
    !     call outfld('LWUP', cam_in%lwup, pcols, lchnk)
    
    !-- Yilun Han 2018
! don't add radiative tendency to GCM temperature in case of superparameterization
! as it was added above as part of crm tendency.
    if (use_SPCAM) ptend%s = 0.

    call physics_update(state, tend, ptend, ztodt)

    if (use_NN_couple .and. nstep >= 0+2) then

          flns(:ncol) = flns_in(:ncol)
          flnt(:ncol) = flnt_in(:ncol)
          fsns(:ncol) = fsns_in(:ncol)
          fsnt(:ncol) = fsnt_in(:ncol)

          ! Diagnostic radiation information By Wang Xin & Han Yilun on 2021-11-13
          call outfld('FLNS', flns , pcols, lchnk   )
          call outfld('FLNT', flnt , pcols, lchnk   )
          call outfld('FSNS', fsns , pcols, lchnk   )
          call outfld('FSNT', fsnt , pcols, lchnk   )
          call outfld('LWUP', cam_in%lwup, pcols, lchnk)
         
          ! do i = 1, ncol
          !     if(fsds_in(i)<-998)then 
          
          !         fsds(i) = fsds_in(i)
          !         cam_out%sols(i) = sols_in(i)
          !         cam_out%soll(i) = soll_in(i)
          !         cam_out%solsd(i) = solsd_in(i)
          !         cam_out%solld(i) = solld_in(i)
          !      end if
          ! end do

          fsds(:ncol) = fsds_in(:ncol)
          cam_out%sols(:ncol) = sols_in(:ncol)
          cam_out%soll(:ncol) = soll_in(:ncol)
          cam_out%solsd(:ncol) = solsd_in(:ncol)
          cam_out%solld(:ncol) = solld_in(:ncol)

          state = state_res
          tend  = tend_res
                
          call physics_ptend_init(ptend)
          ptend%lq(:) = .false.
          ptend%lq(1) = .true. ! 相当于 qtend, 即只有水汽从 DNN 获得
          ptend%ls    = .true.
          ptend%name  = 'ResNet_tend'
          ptend%lu = .false.
          ptend%lv = .false.
          call pbuf_get_field(pbuf, prec_dp_idx,  prec_dp)
          call pbuf_get_field(pbuf, snow_dp_idx,  snow_dp)
          call pbuf_get_field(pbuf, prec_sh_idx,  prec_sh)
          call pbuf_get_field(pbuf, snow_sh_idx,  snow_sh)
          call pbuf_get_field(pbuf, prec_sed_idx, prec_sed)
          call pbuf_get_field(pbuf, snow_sed_idx, snow_sed)
          call pbuf_get_field(pbuf, prec_pcw_idx, prec_pcw)
          call pbuf_get_field(pbuf, snow_pcw_idx, snow_pcw)
          
          ! dT_in, dqv_in, cp_in, flns_in, flnt_in, fsns_in, fsnt_in )
          
          cp_temp(:) = 0.d0
          do i = 1, ncol
             do k = 1, pver
                ptend%s(i,k)   = dT_in(i, k)
                ptend%q(i,k,1) = dqv_in(i, k)
                cp_temp(i) = cp_temp(i)-dqv_in(i,k)*state%pdel(i,k)/1000.d0/gravit
             end do
             if (cp_temp(i)<0) cp_temp(i) = 0.d0
             ! prec_dp(i)  = cp_in(i)
             prec_dp(i)  = cp_temp(i)
             snow_dp(i)  = 0.d0
             prec_sh(i)  = 0.d0
             snow_sh(i)  = 0.d0
             prec_sed(i) = 0.d0
             prec_pcw(i) = 0.d0
             snow_sed(i) = 0.d0
             snow_pcw(i) = 0.d0

            ! tend%flx_net(i) = fsnt(i) - fsns(i) - flnt(i) + flns(i)   
          end do

          call physics_update(state, tend, ptend, ztodt)
          do i = 1, ncol
             do k = 1, pver
                if (abs(state%q(i,k,1))<qvlowlim) state%q(i,k,1)=qvlowlim
             end do
          end do      
    ! Han Yilun & Wang Xin 2021-05-19
        cam_out%srfrad(:ncol) = fsns(:ncol) + cam_out%flwds(:ncol)
        call outfld('SRFRAD  ',cam_out%srfrad,pcols,lchnk)
        call outfld('cp',    cp_temp,   pcols, lchnk)
    endif

    ! diagnostic information by Wang & Han on 2021-11-13
    call t_startf('bc_history_write')
    call diag_phys_writeout(state, cam_out%psl)
    call diag_conv(state, ztodt, pbuf)

    call t_stopf('bc_history_write')

    if (use_SPCAM) then
      call check_energy_chng(state, tend, "spradheat", nstep, ztodt, zero, zero, zero, zero) 
    else 
      call check_energy_chng(state, tend, "radheat", nstep, ztodt, zero, zero, zero, net_flx)
    endif


    call t_stopf('radiation')

    ! Diagnose the location of the tropopause and its location to the history file(s).
    call t_startf('tropopause')
    call tropopause_output(state)
    call t_stopf('tropopause')

    ! Save atmospheric fields to force surface models
    call t_startf('cam_export')
    call cam_export (state,cam_out,pbuf)
    call t_stopf('cam_export')

    ! Write export state to history file
    call t_startf('diag_export')
    call diag_export(cam_out)
    call t_stopf('diag_export')

    !++ Yilun Han 2018
       state%t0(:,:)   = state%t(:,:)
       state%q0(:,:,1) = state%q(:,:,1)
    !-- Yilun Han 2018

end subroutine tphysbc

subroutine phys_timestep_init(phys_state, cam_out, pbuf2d)
!-----------------------------------------------------------------------------------
!
! Purpose: The place for parameterizations to call per timestep initializations.
!          Generally this is used to update time interpolated fields from boundary
!          datasets.
!
!-----------------------------------------------------------------------------------
  use shr_kind_mod,        only: r8 => shr_kind_r8
  use chemistry,           only: chem_timestep_init
  use chem_surfvals,       only: chem_surfvals_set
  use physics_types,       only: physics_state
  use physics_buffer,      only: physics_buffer_desc
  use carma_intr,          only: carma_timestep_init
  use ghg_data,            only: ghg_data_timestep_init
  use cam3_aero_data,      only: cam3_aero_data_on, cam3_aero_data_timestep_init
  use cam3_ozone_data,     only: cam3_ozone_data_on, cam3_ozone_data_timestep_init
  use radiation,           only: radiation_do
  use tracers,             only: tracers_timestep_init
  use aoa_tracers,         only: aoa_tracers_timestep_init
  use vertical_diffusion,  only: vertical_diffusion_ts_init
  use radheat,             only: radheat_timestep_init
  use solar_data,          only: solar_data_advance
#if ( defined WACCM_PHYS )
  use efield,              only: get_efield
  use iondrag,             only: do_waccm_ions
  use qbo,                 only: qbo_timestep_init
#endif
  use perf_mod

  use prescribed_ozone,    only: prescribed_ozone_adv
  use prescribed_ghg,      only: prescribed_ghg_adv
  use prescribed_aero,     only: prescribed_aero_adv
  use aerodep_flx,         only: aerodep_flx_adv
  use aircraft_emit,       only: aircraft_emit_adv
  use prescribed_volcaero, only: prescribed_volcaero_adv


  implicit none

  type(physics_state), intent(inout), dimension(begchunk:endchunk) :: phys_state
  type(cam_out_t),     intent(inout), dimension(begchunk:endchunk) :: cam_out
  
  type(physics_buffer_desc), pointer                 :: pbuf2d(:,:)

  !-----------------------------------------------------------------------------

  ! Chemistry surface values
  call chem_surfvals_set(phys_state)

  ! Solar irradiance
  call solar_data_advance()

  ! Time interpolate for chemistry.
  call chem_timestep_init(phys_state, pbuf2d)

  ! Prescribed tracers
  call prescribed_ozone_adv(phys_state, pbuf2d)
  call prescribed_ghg_adv(phys_state, pbuf2d)
  call prescribed_aero_adv(phys_state, pbuf2d)
  call aircraft_emit_adv(phys_state, pbuf2d)
  call prescribed_volcaero_adv(phys_state, pbuf2d)

  ! prescribed aerosol deposition fluxes
  call aerodep_flx_adv(phys_state, pbuf2d, cam_out)

  ! CAM3 prescribed aerosol masses
  if (cam3_aero_data_on) call cam3_aero_data_timestep_init(pbuf2d,  phys_state)

  ! CAM3 prescribed ozone data
  if (cam3_ozone_data_on) call cam3_ozone_data_timestep_init(pbuf2d,  phys_state)

  ! Time interpolate data models of gasses in pbuf2d
  call ghg_data_timestep_init(pbuf2d,  phys_state)

  ! Upper atmosphere radiative processes
  call radheat_timestep_init(phys_state, pbuf2d)
 
  ! Time interpolate for vertical diffusion upper boundary condition
  call vertical_diffusion_ts_init(pbuf2d, phys_state)

#if ( defined WACCM_PHYS )
  if (do_waccm_ions) then
     ! Compute the electric field
     call t_startf ('efield')
     call get_efield
     call t_stopf ('efield')
  endif
  !----------------------------------------------------------------------
  ! update QBO data for this time step
  !----------------------------------------------------------------------
  call qbo_timestep_init
#endif

  call carma_timestep_init()

  ! Time interpolate for tracers, if appropriate
  call tracers_timestep_init(phys_state)

  ! age of air tracers
  call aoa_tracers_timestep_init(phys_state)

end subroutine phys_timestep_init
! ++ Yilun Han 2021, 用于获取无法被直接获得的 solin 变量
subroutine get_insolation(state, solin_out) 
!----------------------------------------------------------------------- 
! 
! Purpose: 
! Update incoming solar raidiation ++ Yilun Han 2021
! 
!-----------------------------------------------------------------------

use physics_buffer,          only : physics_buffer_desc, pbuf_get_field
use physics_buffer,          only : pbuf_get_index, pbuf_old_tim_idx, pbuf_times
use shr_kind_mod,    only: r8 => shr_kind_r8
use phys_control,    only: phys_getopts
use physics_types,   only: physics_state, physics_tend, physics_ptend, physics_update, physics_ptend_init
use cam_history,     only: outfld
use physconst,       only: cpair, latvap
use constituents,    only: pcnst, qmin, cnst_get_ind
use time_manager,    only: is_first_step, get_nstep
use radiation,       only: radiation_tend
use rad_solar_var,    only: get_variability
use radconstants,     only: rrtmg_sw_cloudsim_band, rrtmg_lw_cloudsim_band, nswbands, nlwbands
use phys_grid,       only: get_rlat_all_p, get_rlon_all_p
use time_manager,    only: get_curr_calday
use cam_control_mod, only: lambm0, obliqr, mvelpp, eccen
use cmparray_mod,        only: CmpDayNite, ExpDayNite
use shr_orb_mod, only: shr_orb_decl

implicit none

!
! Arguments
!
type(physics_state), intent(in) :: state
integer, parameter :: nbndsw = 14
real(r8), parameter :: solar_band_irrad(nbndsw) = & 
   (/ &
    12.11_r8,  20.3600000000001_r8, 23.73_r8, &
    22.43_r8,  55.63_r8, 102.93_r8, 24.29_r8, &
   345.74_r8, 218.19_r8, 347.20_r8, &
   129.49_r8,  50.15_r8,   3.08_r8, 12.89_r8 &
   /)
real(r8), intent(out) :: solin_out(pcols)
real(r8) :: sfac(1:nswbands)  ! time varying scaling factors due to Solar Spectral Irrad at 1 A.U. per band
integer lchnk, ncol, lw, i
real(r8) :: calday                        ! current calendar day
real(r8) :: clat(pcols)                   ! current latitudes(radians)
real(r8) :: clon(pcols)                   ! current longitudes(radians)
real(r8) :: coszrs(pcols), coszrs_new(pcols)                     ! Cosine solar zenith angle
real(r8) :: eccf                 ! Earth/sun distance factor
real(r8) :: delta        ! Solar declination angle
integer :: Nday                      ! Number of daylight columns
integer :: Nnite                     ! Number of night columns
integer, dimension(pcols) :: IdxDay  ! Indicies of daylight coumns
integer, dimension(pcols) :: IdxNite ! Indicies of night coumns


lchnk = state%lchnk
ncol = state%ncol
solin_out(1:ncol)    = 0.d0


calday = get_curr_calday()

call get_variability(sfac)

call get_rlat_all_p(lchnk, ncol, clat)
call get_rlon_all_p(lchnk, ncol, clon)
call zenith (calday, clat, clon, coszrs, ncol)


Nday = 0
Nnite = 0
do i = 1, ncol
   if ( coszrs(i) > 0.0_r8 ) then
      Nday = Nday + 1
      IdxDay(Nday) = i
   else
      Nnite = Nnite + 1
      IdxNite(Nnite) = i
   end if
end do

call CmpDayNite(coszrs, coszrs_new,    Nday, IdxDay, Nnite, IdxNite, 1, pcols)

call shr_orb_decl (calday  ,eccen     ,mvelpp  ,lambm0  ,obliqr  , &
                      delta   ,eccf)


do i = 1, Nday
   solin_out(i)  = sum(sfac(:)*solar_band_irrad(:)) * eccf * coszrs_new(i)
end do
call ExpDayNite(solin_out, Nday, IdxDay, Nnite, IdxNite, 1, pcols)


end subroutine

! ++ Yilun Han 2021, 未被调用
subroutine gather_results_from_NN(state,  tend,  pbuf, cam_in, cam_out, ztodt, &
                                  flns,   flnt,  fsns, fsnt,   fsds,    landm, &
                                  dqv_dt, dT_dt, cp_in, &
                                  flns_in, flnt_in, fsns_in, fsnt_in)

use physics_buffer,          only : physics_buffer_desc, pbuf_get_field
use physics_buffer,          only : pbuf_get_index, pbuf_old_tim_idx, pbuf_times
use shr_kind_mod,    only: r8 => shr_kind_r8
use phys_control,    only: phys_getopts
use physics_types,   only: physics_state, physics_tend, physics_ptend, physics_update, physics_ptend_init
use cam_history,     only: outfld
use physconst,       only: cpair, latvap
use constituents,    only: pcnst, qmin, cnst_get_ind
use time_manager,    only: is_first_step, get_nstep
use radiation,       only: radiation_tend

real(r8), intent(in) :: ztodt                          ! 2 delta t (model time increment)
real(r8), intent(inout) :: fsns(pcols)                   ! Surface solar absorbed flux
real(r8), intent(inout) :: fsnt(pcols)                   ! Net column abs solar flux at model top
real(r8), intent(inout) :: flns(pcols)                   ! Srf longwave cooling (up-down) flux
real(r8), intent(inout) :: flnt(pcols)                   ! Net outgoing lw flux at model top
real(r8), intent(inout) :: fsds(pcols)                   ! Surface solar down flux
real(r8), intent(in) :: landm(pcols)                   ! land fraction ramp

real(r8)  :: fsns_temp(pcols)                   ! Surface solar absorbed flux
real(r8)  :: fsnt_temp(pcols)                   ! Net column abs solar flux at model top
real(r8)  :: flns_temp(pcols)                   ! Srf longwave cooling (up-down) flux
real(r8)  :: flnt_temp(pcols)                   ! Net outgoing lw flux at model top
real(r8)  :: fsds_temp(pcols)                   ! Surface solar down flux



real(r8), intent(in) :: dqv_dt(pcols,pver)                   ! NN moistening
real(r8), intent(in) :: dT_dt(pcols,pver)                   ! NN heaitng

real(r8), intent(in) :: cp_in(pcols)                   ! NN precip

real(r8), intent(in) :: fsns_in(pcols)                   ! Surface solar absorbed flux
real(r8), intent(in) :: fsnt_in(pcols)                   ! Net column abs solar flux at model top
real(r8), intent(in) :: flns_in(pcols)                   ! Srf longwave cooling (up-down) flux
real(r8), intent(in) :: flnt_in(pcols)                   ! Net outgoing lw flux at model top

type(physics_state), intent(inout) :: state
type(physics_tend ), intent(inout) :: tend
type(physics_buffer_desc), pointer :: pbuf(:)
type(cam_in_t),     intent(inout) :: cam_in
type(cam_out_t),     intent(inout) :: cam_out
logical :: lu, lv, ls, lq(pcnst)

!
!---------------------------Local workspace-----------------------------
!
type(physics_ptend)   :: ptend            ! indivdual parameterization tendencies
type(physics_state)   :: state_temp
integer:: nstep, lchnk, ncol, i,j, k
real (r8) :: net_flx(pcols)
! convective precipitation variables
real(r8),pointer :: prec_dp(:)                ! total precipitation from ZM convection
real(r8),pointer :: snow_dp(:)                ! snow from ZM convection
real(r8),pointer :: prec_sh(:)                ! total precipitation from Hack convection
real(r8),pointer :: snow_sh(:)                ! snow from Hack convection

! stratiform precipitation variables
real(r8),pointer :: prec_str(:)     ! sfc flux of precip from stratiform (m/s)
real(r8),pointer :: snow_str(:)     ! sfc flux of snow from stratiform   (m/s)
real(r8),pointer :: prec_pcw(:)     ! total precip from prognostic cloud scheme
real(r8),pointer :: snow_pcw(:)     ! snow from prognostic cloud scheme
real(r8),pointer :: prec_sed(:)     ! total precip from cloud sedimentation
real(r8),pointer :: snow_sed(:)     ! snow from cloud ice sedimentation

lchnk = state%lchnk
ncol = state%ncol

state_temp = state

state_temp%q(:,:,1) = state%q(:,:,1) + dqv_dt(:,:)*ztodt

call radiation_tend(state_temp,ptend, pbuf, &
                    cam_out, cam_in, &
                    cam_in%landfrac,landm,cam_in%icefrac, cam_in%snowhland, &
                    fsns_temp,    fsnt_temp, flns_temp,    flnt_temp,  &
                    fsds_temp, net_flx)

if (use_NN_couple) then

    flns = flns_in
    flnt = flnt_in
    fsns = fsns_in
    fsnt = fsnt_in

    do i = 1, ncol
      net_flx(i) = fsnt(i) - fsns(i) - flnt(i) + flns(i)
      tend%flx_net(i) = net_flx(i)
    end do
endif

call pbuf_get_field(pbuf, prec_dp_idx, prec_dp )
call pbuf_get_field(pbuf, snow_dp_idx, snow_dp )
call pbuf_get_field(pbuf, prec_sh_idx, prec_sh )
call pbuf_get_field(pbuf, snow_sh_idx, snow_sh )
call pbuf_get_field(pbuf, prec_str_idx, prec_str )
call pbuf_get_field(pbuf, snow_str_idx, snow_str )
call pbuf_get_field(pbuf, prec_pcw_idx, prec_pcw )
call pbuf_get_field(pbuf, snow_pcw_idx, snow_pcw )
call pbuf_get_field(pbuf, prec_sed_idx, prec_sed )
call pbuf_get_field(pbuf, snow_sed_idx, snow_sed )


! do i=1,ncol
!    cam_out%precl(i)=0.d0
!    cam_out%precsc(i)=0.d0
!    cam_out%precsl(i)=0.d0
!    prec_dp(i)=cp_in(i)
!    snow_dp(i)=0.d0
!    prec_sh(i)=0.d0
!    snow_sh(i)=0.d0
!    prec_sed(i)=0.d0
!    prec_pcw(i)=0.d0
!    snow_sed(i)=0.d0
!    snow_pcw(i)=0.d0
! enddo

lq(:)=.FALSE.
lq(1)=.TRUE.

call physics_ptend_init(ptend)
ptend%lq(:)=.false.
ptend%lq(1)=.true.
ptend%ls = .true.
ptend%name  = 'NN_tend'
ptend%lu=.false.
ptend%lv=.false.

! ptend%s = dT_dt
! ptend%q(:,:,1) = dqv_dt

do i = 1, ncol
    cam_out%precl(i)=0.d0
    cam_out%precsc(i)=0.d0
    cam_out%precsl(i)=0.d0
    prec_dp(i)=cp_in(i)
    snow_dp(i)=0.d0
    prec_sh(i)=0.d0
    snow_sh(i)=0.d0
    prec_sed(i)=0.d0
    prec_pcw(i)=0.d0
    snow_sed(i)=0.d0
    snow_pcw(i)=0.d0
    ptend%s(i,:) = dT_dt(i,:)
    ptend%q(i,:,1) = dqv_dt(i,:)
end do

if (use_NN_couple) then 
   call physics_update(state, tend, ptend, ztodt)
   call cam_export (state, cam_out, pbuf)
endif

end subroutine
! ++ Yilun Han 2021, 未被调用
subroutine res_save_state_tend(state_save, state, tend_save ,tend,pbuf)
!-----------------------------------------------------------------------------------------------------
! This subroutine is used to save state, tend, cldo, qqcw and dgnumwet so that they can be used
! after they have been changed by conventional physics.
!-----------------------------------------------------------------------------------------------------

  use infnan,          only: inf
  use physics_types,   only: physics_state, physics_tend
  use time_manager,    only: is_first_step
  use physics_buffer,  only: pbuf_get_index, pbuf_old_tim_idx, pbuf_get_field, physics_buffer_desc
  use phys_control,    only: phys_getopts

  implicit none

  type(physics_state),    intent(in) :: state
  type(physics_state),    intent(inout) :: state_save
  type(physics_tend),     intent(in) :: tend
  type(physics_tend),     intent(inout) :: tend_save
  type(physics_buffer_desc), pointer :: pbuf(:)

  integer itim, ifld, ncol, i, lchnk
  real(r8), pointer, dimension(:,:) :: cld        ! cloud fraction
  real(r8), pointer, dimension(:,:) :: qqcw
  logical                           :: use_SPCAM=.true., use_ECPP=.true.

  integer :: cldo_idx
  real(r8) cldo_save(pcols, pver)  ! save for the old cloud fraction
  real(r8), pointer     :: acldy_cen_tbeg(:,:)        ! cloud fraction
  real(r8), pointer, dimension(:,:) :: cldo

   ncol  = state%ncol

   if (.false.) then
      itim = pbuf_old_tim_idx()
      call pbuf_get_field(pbuf, cldo_idx, cldo, start=(/1,1,1/), kount=(/pcols,pver,1/) )
      if (use_ECPP) then
         ifld = pbuf_get_index('CLD')
         call pbuf_get_field(pbuf, ifld, cld, (/1,1,1/),(/pcols,pver,1/))
         ifld = pbuf_get_index('ACLDY_CEN')
         call pbuf_get_field(pbuf, ifld, acldy_cen_tbeg)
         if(is_first_step())then
           acldy_cen_tbeg(:ncol,:) = cld(:ncol, :)
         end if
      endif
   endif ! /*use_SPCAM*/

   
   if (use_SPCAM) then
! Save the state and tend variables to overwrite conventional physics effects
! leter before calling the superparameterization. Conventional moist
! physics is allowed to compute tendencies due to conventional
! moist physics for diagnostics purposes. -Marat

       state_save = state
!      tend_save = tend
       tend_save%dtdt    = inf
       tend_save%dudt    = inf
       tend_save%dvdt    = inf
       tend_save%te_tnd  = inf
       tend_save%tw_tnd  = inf
       tend_save%flx_net = inf

       tend_save%dtdt(:ncol,:pver) = tend%dtdt(:ncol,:pver)
       tend_save%dudt(:ncol,:pver) = tend%dudt(:ncol,:pver)
       tend_save%dvdt(:ncol,:pver) = tend%dvdt(:ncol,:pver)
       tend_save%te_tnd(:ncol)     = tend%te_tnd(:ncol)
       tend_save%tw_tnd(:ncol)     = tend%tw_tnd(:ncol)
       tend_save%flx_net(:ncol)    = tend_save%flx_net(:ncol)

       !cldo_save(:ncol, :) = cldo(:ncol, :)

   endif ! use_SPCAM

end subroutine res_save_state_tend

end module physpkg
