!=======================================================================
!  response : photoionization in the relativistic time-dependent local
!  density approximation (RTDLDA) and in the independent-electron LDA.
!
!  chi0(r,r';w) is built from outgoing-wave Green's functions of the radial
!  Dirac equation; the induced field solves phi = r + K chi0 phi with the
!  dipole Coulomb kernel and the local xc kernel (length gauge).
!  With self-interaction-corrected potentials the occupied-to-occupied parts
!  of chi0 do not cancel, so they are removed (Pauli principle).
!=======================================================================
module response
  use dirac_solver
  implicit none
  complex(dp), parameter :: im1 = (0._dp, 1._dp)
  type :: pauli_t
     integer :: n = 0
     real(dp), allocatable :: f(:), e(:), d(:,:)       ! occupation, energy, overlap density on the response grid
  end type
  type :: response_t
     integer :: i0, np, dec
     real(dp) :: eta, ecut
     integer, allocatable :: ix(:), sup(:)
     real(dp), allocatable :: x(:), wt(:), kxc(:)
     type(pauli_t), allocatable :: pl(:,:)
  end type
contains
  pure real(dp) function c1sq(k1, k2)                   ! squared reduced matrix element <k1||C1||k2>**2
    integer, intent(in) :: k1, k2
    integer :: l1, l2
    real(dp) :: j1, j2, J, t
    c1sq = 0; if (k2 == 0) return
    l1 = merge(k1, -k1-1, k1 > 0); l2 = merge(k2, -k2-1, k2 > 0)
    if (mod(l1+l2, 2) == 0) return
    j1 = abs(k1)-0.5_dp; j2 = abs(k2)-0.5_dp
    if (abs(j1-j2) > 1) return
    J = max(j1, j2)
    if (j1 == j2) then
       t = 0.25_dp/(j1*(j1+1)*(2*j1+1))
    else
       t = (J*J-0.25_dp)/(J*(2*J+1)*(2*J-1))
    end if
    c1sq = (2*j1+1)*(2*j2+1)*t
  end function
  pure subroutine partners(k, kp, n)                    ! dipole-allowed final kappas
    integer, intent(in) :: k
    integer, intent(out) :: kp(3), n
    integer :: t(3), i
    t = [-k, k+1, k-1]; n = 0; kp = 0
    do i = 1, 3
       if (c1sq(k, t(i)) > 0) then
          n = n+1; kp(n) = t(i)
       end if
    end do
  end subroutine
  pure integer function first_ge(r, x)                  ! first index with r(i) >= x (n if none)
    real(dp), intent(in) :: r(0:), x
    integer :: lo, hi, m
    lo = 0; hi = size(r)
    do while (lo < hi)
       m = (lo+hi)/2
       if (r(m) < x) then
          lo = m+1
       else
          hi = m
       end if
    end do
    first_ge = lo
  end function

  !  complex Adams-Moulton integration from i0 (four starting points) to i1, d = +1 or -1
  pure subroutine step_c(gr, V, k, E, c, i0, i1, d, G, F)
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: V(0:), c
    complex(dp), intent(in) :: E
    integer, intent(in) :: k, i0, i1, d
    complex(dp), intent(inout) :: G(0:), F(0:)
    complex(dp) :: hg(0:3), hf(0:3), sg, sf, u, vv, D0
    real(dp) :: a, b
    integer :: i, j
    do j = 0, 3
       i = i0+d*j
       hg(j) = gr%rp(i)*(-k/gr%r(i)*G(i)+(E-V(i)+2*c*c)/c*F(i)); hf(j) = gr%rp(i)*(k/gr%r(i)*F(i)-(E-V(i))/c*G(i))
    end do
    b = d*251/720._dp
    do i = i0+4*d, i1, d
       sg = G(i-d)+d*(646*hg(3)-264*hg(2)+106*hg(1)-19*hg(0))/720
       sf = F(i-d)+d*(646*hf(3)-264*hf(2)+106*hf(1)-19*hf(0))/720
       a = b*gr%rp(i)*k/gr%r(i); u = b*gr%rp(i)*(E-V(i)+2*c*c)/c; vv = -b*gr%rp(i)*(E-V(i))/c
       D0 = (1+a)*(1-a)-u*vv
       G(i) = ((1-a)*sg+u*sf)/D0; F(i) = ((1+a)*sf+vv*sg)/D0
       hg(0:2) = hg(1:3); hf(0:2) = hf(1:3)
       hg(3) = gr%rp(i)*(-k/gr%r(i)*G(i)+(E-V(i)+2*c*c)/c*F(i)); hf(3) = gr%rp(i)*(k/gr%r(i)*F(i)-(E-V(i))/c*G(i))
    end do
  end subroutine
  pure function gradient(f, x) result(g)                ! second-order differences, one-sided at the ends
    complex(dp), intent(in) :: f(:)
    real(dp), intent(in) :: x(:)
    complex(dp) :: g(size(f))
    real(dp) :: h1, h2
    integer :: i, n
    n = size(f); g(1) = (f(2)-f(1))/(x(2)-x(1)); g(n) = (f(n)-f(n-1))/(x(n)-x(n-1))
    do i = 2, n-1
       h1 = x(i)-x(i-1); h2 = x(i+1)-x(i)
       g(i) = -h2/(h1*(h1+h2))*f(i-1)+(h2-h1)/(h1*h2)*f(i)+h1/(h2*(h1+h2))*f(i+1)
    end do
  end function
  pure subroutine wave_number(r, V, k, E, c, w, wp)     ! local wave number with second-order WKB correction
    real(dp), intent(in) :: r(:), V(:), c
    complex(dp), intent(in) :: E
    integer, intent(in) :: k
    complex(dp), intent(out) :: w(:), wp(:)
    complex(dp), dimension(size(r)) :: p2, p, d2
    p2 = ((E-V)**2/c**2+2*(E-V))-k*(k+1)/r**2; p = sqrt(p2)
    where (aimag(p) < 0) p = -p
    d2 = gradient(gradient(1/sqrt(p), r), r); w = sqrt(p2+sqrt(p)*d2)
    where (aimag(w) < 0) w = -w
    wp = gradient(w, r)
  end subroutine
  pure subroutine regular(gr, V, k, E, c, iend, G, F)   ! solution regular at the nucleus
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: V(0:), c
    complex(dp), intent(in) :: E
    integer, intent(in) :: k, iend
    complex(dp), intent(out) :: G(0:), F(0:)
    real(dp) :: x
    integer :: i, l
    G = 0; F = 0
    do i = 0, 3
       x = gr%r(i)/gr%r(0)
       if (k < 0) then
          l = -k-1; G(i) = x**(l+1); F(i) = -(E-V(0))/(c*(2*l+3))*gr%r(i)*G(i)
       else
          F(i) = x**k; G(i) = (E-V(0)+2*c*c)/(c*(2*k+1))*gr%r(i)*F(i)
       end if
    end do
    call step_c(gr, V, k, E, c, 0, iend, 1, G, F)
  end subroutine
  pure subroutine outgoing(gr, V, k, E, c, ist, iend, G, F)  ! outgoing (or decaying) solution from index ist inwards
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: V(0:), c
    complex(dp), intent(in) :: E
    integer, intent(in) :: k, ist, iend
    complex(dp), intent(out) :: G(0:), F(0:)
    complex(dp) :: w(0:12), wp(0:12), ph(0:12), g0, gp
    real(dp) :: r(0:12), vv(0:12)
    integer :: j
    G = 0; F = 0; r = gr%r(ist-12:ist); vv = V(ist-12:ist)
    call wave_number(r, vv, k, E, c, w, wp); ph(0) = 0
    do j = 1, 12
       ph(j) = ph(j-1)+0.5_dp*(w(j)+w(j-1))*(r(j)-r(j-1))
    end do
    do j = 9, 12
       g0 = exp(im1*(ph(j)-ph(12)))/sqrt(w(j)); gp = (im1*w(j)-wp(j)/(2*w(j)))*g0
       G(ist-12+j) = g0; F(ist-12+j) = c*(gp+k/r(j)*g0)/(E-vv(j)+2*c*c)
    end do
    call step_c(gr, V, k, E, c, ist, iend, -1, G, F)
  end subroutine
  !  Real continuum spinor, one per unit energy.  phase: its phase at infinity, up to a
  !  part common to all kappa (the centrifugal tail beyond the grid is integrated).
  subroutine continuum(gr, V, k, E, c, G, F, phase)
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: V(0:), E, c
    integer, intent(in) :: k
    real(dp), intent(out) :: G(0:), F(0:), phase
    complex(dp), allocatable :: gc(:), fc(:)
    complex(dp) :: w(13), wp(13)
    real(dp) :: w0, w1, gp, A2, s, t, p2, h, zz, f0
    integer :: i, j
    integer, parameter :: nt = 200
    allocate(gc(0:gr%n-1), fc(0:gr%n-1)); call regular(gr, V, k, cmplx(E,0._dp,dp), c, gr%n-1, gc, fc)
    i = gr%n-8; call wave_number(gr%r(i-6:i+6), V(i-6:i+6), k, cmplx(E,0._dp,dp), c, w, wp)
    w0 = real(w(7)); w1 = real(wp(7)); G = real(gc); F = real(fc)
    gp = F(i)*(E-V(i)+2*c*c)/c-k/gr%r(i)*G(i)
    A2 = w0*G(i)**2+(gp+w1/(2*w0)*G(i))**2/w0
    phase = atan2(w0*G(i), gp+w1/(2*w0)*G(i))
    zz = V(i)*gr%r(i); h = 1/gr%r(i)/nt; s = 0      ! Simpson in t=1/r with a Coulomb tail
    do j = 0, nt
       t = j*h; p2 = (E-zz*t)**2/c**2+2*(E-zz*t); f0 = -k*(k+1)/(sqrt(p2-k*(k+1)*t*t)+sqrt(p2))
       s = s+f0*merge(1, merge(4, 2, mod(j,2)==1), j==0 .or. j==nt)
    end do
    phase = phase+s*h/3
    G = G*sqrt(2/pi*(1+E/(2*c*c))/A2); F = F*sqrt(2/pi*(1+E/(2*c*c))/A2)
  end subroutine

  subroutine init_response(s, rs, dec, rlow, ecut, eta)
    type(system_t), intent(in) :: s
    type(response_t), intent(out) :: rs
    integer, intent(in) :: dec
    real(dp), intent(in) :: rlow, ecut, eta
    real(dp) :: v(0:s%gr%n-1), dv(0:s%gr%n-1), G(0:s%gr%n-1), F(0:s%gr%n-1), E, cum
    real(dp), allocatable :: tf(:), te(:), td(:,:)
    integer :: i, j, m, n, kp(3), nk, ik, order(s%ns), nb, cnt
    logical :: ok
    n = s%gr%n; rs%i0 = first_ge(s%gr%r, rlow); rs%dec = dec; rs%np = (n-1-rs%i0)/dec+1; rs%eta = eta; rs%ecut = ecut
    allocate(rs%ix(rs%np), rs%x(rs%np), rs%wt(rs%np), rs%kxc(rs%np), rs%sup(s%ns), rs%pl(3,s%ns))
    rs%ix = [(rs%i0+(i-1)*dec, i=1,rs%np)]; rs%x = s%gr%r(rs%ix); rs%wt = s%gr%rp(rs%ix)*dec
    rs%wt(1) = rs%wt(1)/2; rs%wt(rs%np) = rs%wt(rs%np)/2
    call vxc(s%rad/(4*pi*s%gr%r**2), v, dv); rs%kxc = dv(rs%ix)/(4*pi*rs%x**2)
    do i = 1, s%ns                                      ! where each orbital has died out
       cum = 0; rs%sup(i) = 0
       do j = n-1, 0, -1
          cum = cum+s%gr%w(j)*(s%G(j,i)**2+s%F(j,i)**2)
          if (cum > 1e-15_dp) then
             rs%sup(i) = min(n-1, j+1); exit
          end if
       end do
    end do
    order = [(i, i=1,s%ns)]                              ! shells sorted by energy
    do i = 2, s%ns
       m = order(i); j = i-1
       do while (j >= 1)
          if (s%sh(order(j))%E <= s%sh(m)%E) exit
          order(j+1) = order(j); j = j-1
       end do
       order(j+1) = m
    end do
    !$omp parallel do private(kp,nk,ik,nb,cnt,j,m,E,G,F,ok,tf,te,td) schedule(dynamic)
    do i = 1, s%ns
       if (s%sh(i)%E <= -ecut) cycle
       call partners(s%sh(i)%k, kp, nk)
       do ik = 1, nk
          allocate(tf(s%ns), te(s%ns), td(rs%np,s%ns)); nb = 0; cnt = 0
          do j = 1, s%ns
             m = order(j); if (s%sh(m)%k /= kp(ik)) cycle
             call solve_state(s, s%U(:,i), kp(ik), nb, -1._dp, E, G, F, ok); nb = nb+1
             if (.not. ok) cycle
             cnt = cnt+1; tf(cnt) = s%sh(m)%q/(2*abs(kp(ik))); te(cnt) = E
             td(:,cnt) = s%G(rs%ix,i)*G(rs%ix)+s%F(rs%ix,i)*F(rs%ix)
          end do
          rs%pl(ik,i)%n = cnt; rs%pl(ik,i)%f = tf(1:cnt); rs%pl(ik,i)%e = te(1:cnt); rs%pl(ik,i)%d = td(:,1:cnt)
          deallocate(tf, te, td)
       end do
    end do
  end subroutine

  subroutine chi0(s, rs, om, X)                          ! independent-electron response, symmetric
    type(system_t), intent(in) :: s
    type(response_t), intent(in) :: rs
    real(dp), intent(in) :: om
    complex(dp), intent(out) :: X(:,:)
    complex(dp), allocatable :: g1(:), f1(:), g2(:), f2(:), p(:), q(:)
    complex(dp) :: E, W, z
    real(dp) :: cf, sc
    integer :: i, ik, isg, kp(3), nk, k, ist, isup, im, j, nb, n
    n = s%gr%n; X = 0
    allocate(g1(0:n-1), f1(0:n-1), g2(0:n-1), f2(0:n-1), p(rs%np), q(rs%np))
    do i = 1, s%ns
       if (s%sh(i)%E <= -rs%ecut) cycle
       k = s%sh(i)%k; call partners(k, kp, nk); isup = rs%sup(i)
       do ik = 1, nk
          cf = s%sh(i)%q/(2*abs(k))*c1sq(k, kp(ik))
          do isg = 1, -1, -2
             E = s%sh(i)%E+isg*(om+im1*rs%eta); ist = n-1
             if (real(E) < 0) ist = max(min(n-1, first_ge(s%gr%r, s%gr%r(isup)+20/sqrt(2*abs(real(E))))), isup)
             call regular(s%gr, s%U(:,i), kp(ik), E, s%c, ist, g1, f1)
             call outgoing(s%gr, s%U(:,i), kp(ik), E, s%c, ist, rs%i0-1, g2, f2)
             im = min(max(first_ge(s%gr%r, min(s%gr%r(isup), 2._dp)), rs%i0+5), ist-5)
             W = s%c*(g1(im)*f2(im)-f1(im)*g2(im))        ! Wronskian
             p = s%G(rs%ix,i)*g1(rs%ix)+s%F(rs%ix,i)*f1(rs%ix); q = s%G(rs%ix,i)*g2(rs%ix)+s%F(rs%ix,i)*f2(rs%ix)
             sc = maxval(abs(p)); p = p/sc; q = q*(sc*cf/W)
             do j = 1, rs%np                               ! upper triangle: r <= r'
                X(1:j,j) = X(1:j,j)+q(j)*p(1:j)
             end do
             do nb = 1, rs%pl(ik,i)%n
                z = -rs%pl(ik,i)%f(nb)*cf/(E-rs%pl(ik,i)%e(nb))
                do j = 1, rs%np
                   X(1:j,j) = X(1:j,j)+(z*rs%pl(ik,i)%d(j,nb))*rs%pl(ik,i)%d(1:j,nb)
                end do
             end do
          end do
       end do
    end do
    do j = 1, rs%np
       X(j,1:j-1) = X(1:j-1,j)
    end do
  end subroutine

  subroutine field(s, rs, om, phi, tot, lda)              ! induced field and total cross sections (Mb)
    type(system_t), intent(in) :: s
    type(response_t), intent(in) :: rs
    real(dp), intent(in) :: om
    complex(dp), intent(out) :: phi(:)
    real(dp), intent(out) :: tot, lda
    complex(dp), allocatable :: X(:,:), A(:,:)
    complex(dp) :: up, dn(rs%np)
    integer :: i, j, n
    n = rs%np; allocate(X(n,n), A(n,n)); call chi0(s, rs, om, X)
    do j = 1, n                                            ! A = 1 - K chi0, K = r<|r>^2/3 + fxc: two running sums
       dn(n) = 0
       do i = n-1, 1, -1
          dn(i) = dn(i+1)+rs%wt(i+1)*X(i+1,j)/rs%x(i+1)**2
       end do
       up = 0
       do i = 1, n
          up = up+rs%wt(i)*rs%x(i)*X(i,j)
          A(i,j) = -((up/rs%x(i)**2+rs%x(i)*dn(i))/3+rs%kxc(i)*X(i,j))*rs%wt(j)
       end do
       A(j,j) = A(j,j)+1
    end do
    phi = rs%x; call solve_complex(A, phi)
    tot = 0; lda = 0
    do j = 1, n
       tot = tot+rs%wt(j)*aimag(phi(j)*sum(rs%wt*rs%x*X(:,j))); lda = lda+rs%wt(j)*rs%x(j)*aimag(sum(rs%wt*rs%x*X(:,j)))
    end do
    tot = -4*pi*om/C0/3*tot*MB; lda = -4*pi*om/C0/3*lda*MB
  end subroutine
  subroutine solve_complex(A, b)                           ! LU with partial pivoting
    complex(dp), intent(inout) :: A(:,:), b(:)
    integer :: n, i, j, p, m, j0
    complex(dp) :: t
    integer, parameter :: nb = 32
    n = size(b)
    do j0 = 1, n, nb                                       ! panels of nb columns, then the columns to their right
       do j = j0, n
          if (j < j0+nb) then
             do i = j0, j-1
                A(i+1:n,j) = A(i+1:n,j)-A(i,j)*A(i+1:n,i)
             end do
             p = j-1+maxloc(abs(real(A(j:n,j)))+abs(aimag(A(j:n,j))),1)
             if (p /= j) then
                do m = 1, n
                   t = A(j,m); A(j,m) = A(p,m); A(p,m) = t
                end do
                t = b(j); b(j) = b(p); b(p) = t
             end if
             A(j+1:n,j) = A(j+1:n,j)/A(j,j)
          else
             do i = j0, min(j0+nb-1, n)
                A(i+1:n,j) = A(i+1:n,j)-A(i,j)*A(i+1:n,i)
             end do
          end if
       end do
    end do
    do j = 1, n
       b(j+1:n) = b(j+1:n)-b(j)*A(j+1:n,j)
    end do
    do j = n, 1, -1
       b(j) = b(j)/A(j,j); b(1:j-1) = b(1:j-1)-b(j)*A(1:j-1,j)
    end do
  end subroutine

  !-------------------------------------------- angular distribution
  pure real(dp) function ylm(l, m, x)                      ! spherical harmonic at azimuth 0, x = cos(theta)
    integer, intent(in) :: l, m
    real(dp), intent(in) :: x
    real(dp) :: p, p1, p2
    integer :: i, a
    a = abs(m); ylm = 0; if (a > l) return
    p = sqrt(1/(4*pi))
    do i = 1, a
       p = -p*sqrt((2*i+1)/(2._dp*i))*sqrt(max(1-x*x, 0._dp))
    end do
    p1 = 0
    do i = a+1, l
       p2 = p1; p1 = p; p = sqrt((4._dp*i*i-1)/(i*i-a*a))*(x*p1-sqrt(((i-1._dp)**2-a*a)/(4*(i-1._dp)**2-1))*p2)
    end do
    ylm = p; if (m < 0 .and. mod(a,2) == 1) ylm = -p
  end function
  pure real(dp) function cg(k, tm, ts)                     ! <l m-s 1/2 s | j m>, tm = 2m, ts = 2s = +-1
    integer, intent(in) :: k, tm, ts
    integer :: l
    real(dp) :: m
    l = merge(k, -k-1, k > 0); m = tm/2._dp; cg = 0; if (abs(tm) > 2*abs(k)-1) return
    if (k < 0) then
       cg = sqrt((l+ts*m+0.5_dp)/(2*l+1))
    else
       cg = -ts*sqrt((l-ts*m+0.5_dp)/(2*l+1))
    end if
  end function
  pure real(dp) function costheta(k1, k2, tm)              ! <k1 m| cos(theta) |k2 m>
    integer, intent(in) :: k1, k2, tm
    integer :: l1, l2, lg, ts, mu
    l1 = merge(k1, -k1-1, k1 > 0); l2 = merge(k2, -k2-1, k2 > 0); costheta = 0
    if (abs(l1-l2) /= 1) return
    lg = max(l1, l2)
    do ts = -1, 1, 2
       mu = (tm-ts)/2; if (abs(mu) > min(l1, l2)) cycle
       costheta = costheta+cg(k1, tm, ts)*cg(k2, tm, ts)*sqrt(real(lg*lg-mu*mu, dp)/((2*lg+1)*(2*lg-1)))
    end do
  end function
  !  beta from the intensities along and across the polarisation; T = radial amplitude * exp(i phase)
  pure real(dp) function asymmetry(k, kp, nk, T)
    integer, intent(in) :: k, kp(3), nk
    complex(dp), intent(in) :: T(3)
    real(dp) :: y(2), x
    complex(dp) :: a
    integer :: ia, tm, ts, ik, l
    do ia = 1, 2
       x = 2-ia; y(ia) = 0
       do tm = -(2*abs(k)-1), 2*abs(k)-1, 2
          do ts = -1, 1, 2
             a = 0
             do ik = 1, nk
                l = merge(kp(ik), -kp(ik)-1, kp(ik) > 0)
                a = a+T(ik)*costheta(kp(ik), k, tm)*cg(kp(ik), tm, ts)*ylm(l, (tm-ts)/2, x)
             end do
             y(ia) = y(ia)+abs(a)**2
          end do
       end do
    end do
    asymmetry = y(1)/((y(1)+2*y(2))/3)-1
  end function

  subroutine partial(s, rs, i, om, phi, sig, beta)         ! shell i: LDA and RTDLDA cross section (Mb) and beta
    type(system_t), intent(in) :: s
    type(response_t), intent(in) :: rs
    integer, intent(in) :: i
    real(dp), intent(in) :: om
    complex(dp), intent(in) :: phi(:)
    real(dp), intent(out) :: sig(2), beta(2)
    real(dp) :: G(0:s%gr%n-1), F(0:s%gr%n-1), d(0:s%gr%n-1), ph, pre, E
    complex(dp) :: T(3,2), z
    integer :: kp(3), nk, ik
    sig = 0; beta = 0; E = s%sh(i)%E+om; if (E <= 1e-3_dp) return
    call partners(s%sh(i)%k, kp, nk)
    do ik = 1, nk
       call continuum(s%gr, s%U(:,i), kp(ik), E, s%c, G, F, ph)
       d = s%G(:,i)*G+s%F(:,i)*F
       pre = 4*pi**2*om/(3*C0)*s%sh(i)%q/(2*abs(s%sh(i)%k))*c1sq(s%sh(i)%k, kp(ik))*MB
       T(ik,1) = sum(s%gr%w*d*s%gr%r); z = sum(rs%wt*d(rs%ix)*phi); T(ik,2) = z
       sig = sig+pre*abs(T(ik,:))**2; T(ik,:) = T(ik,:)*exp(im1*ph)
    end do
    beta(1) = asymmetry(s%sh(i)%k, kp, nk, T(:,1)); beta(2) = asymmetry(s%sh(i)%k, kp, nk, T(:,2))
  end subroutine
end module
