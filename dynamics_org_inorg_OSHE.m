clear all
%close all
format compact
%%% Define Constants
display('  Defining Constants')
%%% Physical Constants
hbar = 6.626*(10^-34)*(10^3)...     % Plank's constant                 meV.ps
    /(2*pi*1.6*10^-19)*10^12;
c = 3*10^14*10^-12;                 % Speed of Light                   um/ps
me = 511*10^6/c^2;                  % Free electron mass               meV/c^2
% Set time range for calculation
tfinish = 3;                       % Finish time                     ps
tstep = 0.003;

% Display corresponding energy grid characteristics

display(['  Emax: ' sprintf('%1.4f',pi*hbar/tstep),' meV']);
display(['  dE: ' sprintf('%1.4f',2*pi*hbar/tfinish),' meV']);

% Grids for time and energy scales

timescale = 0:tstep:tfinish;                                   %      ps
Escale = -pi*hbar/tstep:2*pi*hbar/tfinish:pi*hbar/tstep;       %      meV
Nt = length(timescale);

m0 = 0.66;
mxx = m0*1*10^-4*me ;
myy = mxx ;

%%%  Pump parameters
Gam0 = 0.6 ;  % Polariton decay rate            meV
P0 = 20; % pump strength
kp = 6; % incident pump wavevector
spot=12;
tau=0.1;
Ep = hbar^2 * kp^2/(2*mxx); %mev Pump energy

V0=1.5;
corr_length=0.5;


Delta = 0; % XY meV splitting
beta = 0.05/8; % TE-TM splitting
Zman = 0; % meV Zemann splitting
%%% Microcavity parameters





% Grid Parameters
Nx = 320; Ny = Nx ;  NN = Nx*Ny;                       % Number of points
xmax = 50; ymax = xmax;                        % Set grid ranges            um
dx=2*ymax/Ny;

%%% Generate Grids
x1d = ((1:Nx)-Nx/2-1)*2*xmax/Nx;
kx1d = ((1:Nx)-Nx/2-1)*pi/xmax;
y1d = ((1:Ny)-Ny/2-1)*2*ymax/Ny;
ky1d = ((1:Ny)-Ny/2-1)*pi/ymax;

[x,y] = meshgrid(x1d,y1d);  [kx,ky] = meshgrid(kx1d,ky1d);


%%% boudary wall potentail
potenavg=1;
mius_inten=zeros(potenavg,Nx,Ny);
plus_inten=zeros(potenavg,Nx,Ny);
for N_potentia=1:potenavg
    disorder_potential=disorder(Nx,Ny,dx,V0,corr_length);
    Vxy = -1i*Gam0 +  zeros(Ny,Nx)+ disorder_potential;

    %%% Dispersion
    % Photon Dispersion
    Ek = (hbar^2/(2*mxx)).*kx.^2 + (hbar^2/(2*myy)).*ky.^2;
    Om1 = Delta  + beta.*(kx.^2-ky.^2);
    Om2 = 2*beta.*(kx.*ky);


    %%%%%%%%%%%%%%%%%% energy shift to make faster calculation %%%%%%%%%%%%%%
    Ek =  Ek - Ep;


    %%% Apply fftshifts (to avoid fftshifts in fcalc gradient function)
    Ek = fftshift(Ek); Om1 = fftshift(Om1); Om2 = fftshift(Om2);




    Fx = P0.*exp(1i*kp.*x).*exp(-((x-x1d(floor(Nx/2))).^2+(y-y1d(floor(Nx/2))).^2)./(spot/dx)^2);
    figure(1)
    pcolor(real( Fx) );

    %%

    Vxy = reshape(Vxy,Nx*Ny,1) ; Fx = reshape(Fx,Nx*Ny,1) ;

    %%% Define Initial Conditions

    Y = 10^-3 .* (  randn(2*Nx*Ny,1) + 1i.* randn(2*Nx*Ny,1) );
    %%% Options for ODE Solver

    %options = odeset('Stats','off','RelTol',10^-9,'AbsTol',10^-12);
    options = odeset('Stats','off');

    %%% Solve main dynamics

    [~,Y] = ode113(@fcalc2,timescale,Y,options, Ek, Om1, Om2, Vxy, Fx, Zman, Nx,Ny,hbar,tau);

    %display(['  max blueshift: ' sprintf('%1.4f',alpha*max(max(abs(Y).^2))),' meV']);

    %%% Fourier transforms to energy domain

    psi_Ex = fftshift(ifft(Y,[],1),1);
    IEx = abs(psi_Ex).^2;

    %%% Calculate Dispersion along x-axis
    %%

    IEk = zeros(Nt,Ny);
    Itk = zeros(Ny,Nx);
    for i=1:Nt
        psi_Ek_dam = fftshift( fft2(ifftshift(reshape( psi_Ex(i,1:NN),  Ny,Nx))) );
        psi_t_dam = fftshift( fft2(ifftshift(reshape( Y(i,1:NN),  Ny,Nx))) );
        for j = floor(Nx/2)
            IEk(i,:) = IEk(i,:) + abs(psi_Ek_dam(:,j)').^2;
        end
        Itk = Itk   + (abs(psi_t_dam).^2);
    end



    %%

    figure(2)
    %IEk = abs(psi_Ek).^2;
    pcolor( ky(:,1), Escale, log( IEk)  ); shading flat ;
    %pcolor(Itk)
    colormap jet; colorbar
    xlabel('k_y (\mum^{-1})','fontsize',16);
    ylabel('E(meV)','fontsize',16);
    title('|\psi|^2','fontsize',16);

    %%
    figure(3)
    tola2=2e4;

    for i=  Nt
        %IEk = abs(psi_Ek).^2;
        %pcolor( ky(:,1), Escale, log(1+ IEk)  ); shading flat ;
        axis equal; axis tight
        colormap jet; colorbar
        xlabel('x (\mum )','fontsize',16);
        ylabel('y','fontsize',16);
        title('|\psi|^2','fontsize',16);

        subplot(2,2,1)
        psi_t_dam1 = fftshift( fft2(ifftshift(reshape( Y(i,1+NN:NN+NN),  Ny,Nx))) );
        pcolor( kx,ky,abs(psi_t_dam1).^2); shading flat

        subplot(2,2,2)
        psi_t_dam2 = fftshift( fft2(ifftshift(reshape( Y(i,1:NN),  Ny,Nx))) );
        pcolor( kx,ky,abs(psi_t_dam2).^2); shading flat
        %pcolor(  (1 + reshape( abs(Y(i,1:NN)).^2 ,Ny,Nx) )  ); shading flat ;


        mius_inten(N_potentia,:,:)=abs(psi_t_dam2).^2 -abs(psi_t_dam1).^2;
        plus_inten(N_potentia,:,:)=abs(psi_t_dam2).^2 +abs(psi_t_dam1).^2;

        subplot(2,2,3)

        pcolor( kx,ky,(abs(psi_t_dam2).^2 -abs(psi_t_dam1).^2)./(abs(psi_t_dam2).^2 +abs(psi_t_dam1).^2+tola2) ); shading flat; colorbar; caxis([-0.5 0.5]);
        axis equal;

        %pcolor(  (1 + reshape( abs(Y(i,1:NN)).^2 ,Ny,Nx) )  ); shading flat ;

        pause(.2)
    end



    %%
end
%%
save data_single.mat








