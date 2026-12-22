function generate_matlab()
% Run from the package root. Writes separate files and checks Python parity.
state = 271828;
k = (0:149999)'; slot = floor(k/150)+1; u=mod(k,150); device=u+1;
cell=floor(u/50)+1; channel=mod(u,10)+1; group=floor(mod(u,50)/10)+1;
active=double(mod(slot-1,5)==group-1); M=4*4.^mod(u,3);
bs=[0 0;500 0;250 433.0127018922193];
r=30+200*draw(150); a=2*pi*draw(150);
xy=bs(floor((0:149)'/50)+1,:)+[r.*cos(a) r.*sin(a)];
dist=zeros(150,3);
for j=1:3
 dist(:,j)=sqrt(sum((xy-bs(j,:)).^2,2));
end
G=10.^(-(32+32*log10(dist(device,:)))/10).*(-log(reshape(draw(450000),3,[])'));
power_dbm=10+10*draw(150000); w=10.^(power_dbm/10);
idx=sub2ind(size(G),k+1,cell); direct=G(idx);
I=zeros(size(k));
for j=1:3
 q=k+1+50*(j-cell);
 I=I+(cell~=j).*w(q).*G(sub2ind(size(G),q,cell));
end
gain1=G(:,1);gain2=G(:,2);gain3=G(:,3);
gain_db=10*log10(direct);interference_dbm=10*log10(I);
sinr_db=power_dbm+10*log10(direct./(I+1e-10));
split=1+(slot>700)+(slot>850);
T=table(slot,device,cell,channel,group,active,M,gain1,gain2,gain3,gain_db,interference_dbm,sinr_db,power_dbm,split);
if ~exist('matlab_data','dir'), mkdir('matlab_data'); end
writetable(T,'matlab_data/all.csv');
names={'train','validation','test'};
for j=1:3
 writetable(T(split==j,:),['matlab_data/' names{j} '.csv']);
end
if isfile('data/all.csv')
 A=readmatrix('data/all.csv'); B=table2array(T);
 assert(isequal(size(A),size(B)));
 tol=1e-7*max(abs(A),1e-17);tol(:,11:14)=tol(:,11:14)+1e-6;
 assert(all(abs(A(:)-B(:))<=tol(:)),'Parity failed. Inspect the largest deviations.');
 disp('All rows matched within tolerance.');
end
 function v=draw(n)
  v=zeros(n,1);
  for ii=1:n
   state=mod(16807*state,2147483647);
   v(ii)=state/2147483647;
  end
 end
end
