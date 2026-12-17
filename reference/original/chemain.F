      IMPLICIT REAL*8 (A-H,O-Z)
      PARAMETER  (NMR=50,NMK=20,NMP=2,NMA=10)
      Character*16 NAZ
      Character*128 AAA
      REAL*8 MIT
      DIMENSION ALF(NMK),H(NMK),ALF00(NMK)
      COMMON /NNN/KM,KR,NA    /HIT/ HIT(6,NMK*NMP) /SIS/ SIS(6,NMK*NMP)
     *       /NAZ/ NAZ(NMK)   /SMU/SMU(NMK)  /CONST/RG
     *       /LAM/ ALAM(NMK*NMA) /NU/ NU(NMA)
     *       /MIT/ MIT(7,NMK*NMP)
     *       /LOS/UU,AM,AI,AE/IOBR/IOBR
      open (15,file='main.init')
      READ(15,*) INIW
      CALL NDHIM
      NULL=0
      IOBR=1
         read ( 15,* )
         read ( 15,* ) UU,P,T,IPR,AAA,NNN,DLX
         IF(IPR.NE.5)UU=1.0D0
       open (16,file=AAA,recl=1000)
c       open (17,file='tmp',recl=1000)
c         WRITE(16,*) '#',RO,P,T,IPR
         read ( 15,*)
         read ( 15,*) (ALF00(i),i=1,KM)
c         write ( 16,*) (NAZ(i),i=1,KM)
c         write ( 16,*) (ALF00(i),i=1,KM)
      Call OpenO_GRG(IPR)
      open(17,file='calc_times.rez',access='sequential',RECL=100)
      open(18,file='calc_layers.rez',access='sequential',RECL=1000)
      NZ18S=1
      NZ17=0
      IF(INIW.NE.0)THEN
 717  CONTINUE         
      READ(17,*,ERR=777,END=777) I1,TI1,HT1,I2,NZ18S 
      NZ17=NZ17+1
      GO TO 717
 777  CONTINUE
      DO I=1,NZ18S
      READ(18,*,ERR=778,END=778) 
      ENDDO
      NZ18S=NZ18S+2
      WRITE(18,*)
      GOTO 780
 778  CONTINUE
      NZ18S=1
 780  CONTINUE     
      ENDIF
      SUM1=0.0D0
	DO I=1,KM
	SUM1=SUM1+ALF00(i)
	ENDDO
      VMU=0.D0 
	DO I=1,KM
	ALF00(i)=ALF00(i)/SUM1
      VMU=VMU+ALF00(i)*SMU(I)
	ENDDO
      TISUM=0.0D0
	KEY=0
      read ( 15,* )
      WRITE (16,*) '# Neravnoves. raschet  '
      DO I = 1,KM
      ALF(I)=ALF00(I)/VMU
      ENDDO
c      IF(IPR.EQ.1.OR.IPR.EQ.3)
c     *CALL GAZPAR(1,U,P,T,RO,A,E0,H0,SS,VM,CAP,ALF,KM,IT)       
c      IF(IPR.EQ.2.OR.IPR.EQ.4.OR.IPR.EQ.5)
      CALL GAZPAR(2,U,P,T,RO,A,E0,H0,SS,VM,CAP,ALF,KM,IT)
      IF(IPR.EQ.5)THEN
      IF(UU.LT.A)THEN
      WRITE(16,*) '# SOLUTION IS EXCEPTED U<A', UU, AA
      GO TO 20
      ENDIF
      AM=RO*UU
      AI=P+RO*UU**2
      AE=H0+UU**2/2.D0
      IF(IPR.EQ.5)THEN
c      U=UU/3
      CALL GAZPAR(5,U,P,T,RO,A,E0,H0,SS,VM,CAP,ALF,KM,IT) 
      ENDIF 
      ENDIF
      VV=1.D0/RO
c      WRITE (16,*)
c     * '#DLX,KEY,U,P,T,RO,V,A,H,E,S,VM,CAP,NAZ=',(NAZ(I),I=1,KM)
      WRITE (16,1012)
     * TISUM,U,P,T,RO,VV,A,H0,E0,SS,VM,CAP,KEY,KM,(Alf(i),i=1,KM)
      NZ18=NZ18S
      WRITE (18,1013)
     * TISUM,U,P,T,RO,VV,A,H0,E0,SS,VM,CAP,NULL,KEY,KM,(Alf(i),i=1,KM)
      DO II=1,NNN
      DLX0=DLX
      CALL NEQ_EV(IPR,DLX0,U,RO,T,P,A,E0,H0,SS,VM,CAP,ALF,KM,KEYER)
c      CALL GAZPAR(4,P,T,RO,A,EE0,H0,SS,VM,CAP,ALF,KM,IT)  
	TISUM=TISUM+DLX
      VV=1.D0/RO
      NZ18=NZ18+1
      WRITE (16,1012) TISUM,U,P,T,RO,VV,A,H0,E0,SS,
     * VM,CAP,KEYER,KM,(Alf(i),i=1,KM)
      WRITE (18,1013) TISUM,U,P,T,RO,VV,A,H0,E0,SS,
     * VM,CAP,NULL,KEYER,KM,(Alf(i),i=1,KM)
      IF(KEYER.EQ.0)THEN
      WRITE(16,*) '# SOLUTION NOT FOUND TISUM=', TISUM,' II= ',II
      WRITE(6,*) ' SOLUTION NOT FOUND TISUM=', TISUM,' II= ',II
      GO TO 20
      ENDIF
      ENDDO
c      GO TO 10
 20   CONTINUE
        Close(15)
        Close(16)
      WRITE(17,*) '0 ',TISUM,DLX,NZ18S,NZ18,'  0'
         Close(17)
        Close(18)

 1012 FORMAT(1X,1P12(E12.5,1X),1X,I8,I8,1X,25(1X,1PE12.5,1X))
 1013 FORMAT(1X,1P12(E12.5,1X),1X,I8,I8,I8,1X,25(1X,1PE12.5,1X))
      PAUSE 'To close, press ENTER'
      STOP
      END
      SUBROUTINE NDHIM
      IMPLICIT REAL*8(A-H,O-Z)
      REAL*8     MIT
      Character*16 NAZ
      Character*128 BUFM,BUFR
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
      DIMENSION LPORK(NMK),F(13,NMK*NMP),ALF(NMK),HH(NMK),GH(NMK),
     *          HT(NMK),SS(NMK) 
	COMMON /NNN/KM,KR,NA/RIT/RIT(7,NMR)/SMU/SMU(NMK)
     *       /CXEMA/ DLT,SIGMA,EPSG,EPSH/ITGM/ITGM/ITHM/ITHM
     *       /KEYERROR/KEYERROR /CONST/RGAZU
     * /SIR/ SIR(3,NMR)   /SOR/ SOR(7,NMR)/HIT/ HIT(6,NMK*NMP)
     * /MMM/ MM(23,NMR) /MIT/ MIT(7,NMK*NMP) /SIS/ SIS(6,NMK*NMP)
     * /LAM/ ALAM(NMA*NMK) /NU/ NU(NMA) /NAZ/ NAZ(NMK)
     */SKP/ SP(NMR) /SKM/ SM(NMR) /PRTN/LIST/ANU/ANU(20,NMR)
       RGAZU = 8.3144D0
       SIGMA = 0.4D0
       ITHM = 10
       ITGM = 100
       EPSG = 1.0D-10
       EPSH = 1.0D-4
C_______________________________________________________________________
C
C     Termodinamic propertis
C_______________________________________________________________________
C
      READ(15, '(A)') BUFM 
      READ(15, '(A)') BUFR 
      open(5,file=BUFM,access='sequential',recl=210)
      READ(5,*,ERR=110) KM,NA
      WRITE(6,*) KM,NA
c      READ(5,*,ERR=110) P0,T0,W0,R0
      CALL VVODD(NA,KM,LPORK,NAZ,ALAM,F,ALF,NU,SMU)
c            WRITE(6,*) (LAM(i),i=1,NMA*NMK)
      IF(KEYERROR.NE.0) GO TO 110
      CALL HKOF(KM,F,HIT)
      CALL SKOF(KM,F,SIS)
      CALL MUKOF(KM,HIT,SIS,MIT)
c      CALL DKOF(KM,NA,MIT,LAM,DIT)
      Close(5)

C_______________________________________________________________________
C
C     KINETICAL MECHANISM
C_______________________________________________________________________
C
      open(5,file=BUFR,access='sequential')
       READ(5,*,ERR=120) KR
       WRITE(6,*) KR
       CALL VVODR(KM,KR,LPORK,NAZ,SIR,SOR,MM,ANU)
      IF(KEYERROR.NE.0) GO TO 120
       CLOSE(5)
      CALL CONTROL_TD(F)
      CALL CONTROL_CK
      RETURN
 110  WRITE(6,*) 'ERROR IN BUFERM'
      STOP
 120  WRITE(6,*) 'ERROR IN BUFERK'
      STOP
      END
      SUBROUTINE CONTROL_CK
      IMPLICIT REAL*8 (A-H,O-Z)
      Character*16 NAZ
      COMMON /NNN/KM,KR,NA
     * /SIR/ SIR(3,1) /SOR/ SOR(7,1)
     * /MMM/ MM(23,1)  /NAZ/ NAZ(1)  /SKP/SP(1) /SKM/SM(1)
      COMMON /DIAPAZON/ TMAX2(1) /ITIPV/ITIPV(1)/ANU/ANU(20,1)
       open (2,file='cont_ck.res',access='sequential')
        write(2,*) 'kr=',kr
           DO j= 1,KR
            T1 = 100.0D0
               WRITE(2,*) 'Reakcija N ', j
               CALL PRINTR(KM+1,J,J,MM,ANU,SIR,NAZ,2)
            DO I = 1,101
             CALL SKPRAL(T1)
             CALL SKOBAL(T1)
c         WRITE(2,1102) T1,SP(j),SM(j)
c 1102    FORMAT(1X,1P3(1X,E12.5))
	
         WRITE(2,1102) T1,SP(j),SM(j)
 1102    FORMAT(1X,4(1X,1PE12.5,1X))
           T1=T1+100.0D0
            ENDDO
            ENDDO
          Close(2)
         RETURN
         END
       SUBROUTINE NEQ_EV
     * (IPR,DLX1,U,RO,T,P,A,E,H,SE,VM,CAP,ALF1,KM,NMS)
      IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=50,NMK=20,NMP=2,NMA=10)
      character*16 NAZ
      COMMON /SMU/SMU(1) /NAZ/ NAZ(1) /PRTN/LIST
      DIMENSION ALF1(KM),ALF(NMK),ALF0(NMK),ALFS(NMK),
     *          FIM0(NMK),FIB0(NMK),FIM1(NMK),FIB1(NMK)
             V = 1.0D0/RO
             DO J=1,KM
             ALF(J) = ALF1(j)
             IF(ALF(J).LE.1.0D-30)ALF(J)=1.0D-30
	ALFS(J)=ALF(J)
	ALF0(J)=ALF(J)
             END DO
      IF(LIST.EQ.1)THEN
        WRITE(6,*) 'DLX=',DLX,'T=',T,'E=',E,
     *             'RO=',RO,'KM=',KM
      ENDIF
      R0 = RO
      T0 = T
      KEYER = 1
      NMS0 = 10000000
      NMS = NMS0
      NS = 0
      DLX=DLX1
      DLX0 = DLX
      DLX = 1.0D-10
      SDLX = 0.0D0
	DLXS=DLX
      CALL SKPRAL(T0)
      CALL SKOBAL(T0)
      IK=0
 10   CONTINUE
      DO I = 1,KM
         ALFS(I)=ALF0(I)
         ALF0(I)=ALF(I)
      ENDDO
      DH=DLX/DLXS
      ALFA=1.00D0
1110  CONTINUE
      ALFA=ALFA*0.8D0
      DO  I=1,KM
      GGG1=ALF(I)+ALFA*(ALF0(I)-ALFS(I))*DH
      IF(GGG1.LT.0.0D0)GO TO 1110
      ALF(I)=GGG1
      ENDDO   
      VM0=VESML(ALF0,KM)
      CALL GAZPAR(IPR,U,P,T0,R0,A,E,H,SE,VM,CAP,ALF0,KM,IT)
      CALL SKPRAL(T0)
      CALL SKOBAL(T0)

c      WRITE (16,1012) TISUM,KEYER,P,T,RO,H0,E0,SS,VM,CAP,(Alf(i),i=1,KM)
      CALL FIMBR(R0,VM0,ALF0,FIM0,FIB0)
       DO I=1,KM
      FIM0(I)=FIM0(I)/U
      FIB0(I)=FIB0(I)/U
      ENDDO
 20   CONTINUE
 	DLXS=DLX
      CALL INTGRT
     *(IPR,DLX,U,R0,T0,P,A,E,H,SE,ALF0,FIM0,FIB0,ALF,FIM1,FIB1,KM,ISHOD)
      RO=R0
      T=T0
      IF(ISHOD.EQ.0)THEN
	NMS=NMS0	
         IK=NS
         DO I = 1,KM
         ALF(I)=ALF0(I)
c         ALF0(I) = ALF(I)
         ENDDO
         DLX=0.5D0*DLX
c         IF(NMS.GT.100000)GO TO 30
c         WRITE(6,*) 'NS=',NS,'DLX=',DLX
         IF(DLX.GT.0.0D0)GO TO 20
         GO TO 30
      ENDIF
      SDLX = SDLX+DLX
      NS = NS + 1
      IF(NS-IK.GT.10)THEN
         DLX=1.2D0*DLX
      ENDIF
      IF(SDLX.LT.DLX0)THEN
	IF(SDLX+DLX.GT.DLX0)THEN
	DLX=DLX0-SDLX
      SDLX=DLX0
	NMS=NS+1
      ENDIF
      ENDIF
      IF(SDLX.EQ.DLX0)THEN
      NMS=NS    
      GO TO 30
      ENDIF
      IF(NS.LT.NMS)GO TO 10
 30   CONTINUE
c      DD = DABS(SDLX-DLX0)
      IF(SDLX.LT.DLX0)THEN
        WRITE(6,*) 'INTGRT - ERROR SDLX=',SDLX,' DLX0=',DLX0
        NMS=0
        RETURN
      ENDIF
      VM = 0.0D0
      DO I = 1,KM
        IF(ALF(I).LE.1.0D-30)ALF(I)=0.0D0
        VM = VM + ALF(I)
        ALF1(I) = ALF(I)
      ENDDO
      VM = 1.0D0/VM
      RO=R0
      T=T0
      CALL GAZPAR(IPR,U,P,T,RO,A,E,H,SE,VM,CAP,ALF1,KM,IT)
      DLX1=SDLX
      RETURN
      END
      SUBROUTINE INTGRT
     *(IPR,DLX,U,R0,T0,P,A,E,H,SE,GM0,FIM0,FIB0,GM1,FIM1,FIB1,N,ISHOD)
      IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=50,NMK=20,NMP=2,NMA=10)
      COMMON /CXEMA/DLLX,S,EPSG,EPS
     *       /ITHM/ITHM/PRTN/LIST
      DIMENSION GM0(N),GM1(N),FIM0(NMK),FIB0(NMK),
     *              F1(NMK),F2(NMK),GM2(NMK),GM3(NMK),RAB(NMK),FF(NMK),
     *              FIM1(NMK),FIB1(NMK)
C_____________________________________________________________________C
          R=R0
          T=T0
          RO=R
          SSS=1.D0-S
          A1=DLX*S
          A2=DLX*SSS
          ISHOD=0
          IT=0
          DO 10 I=1,N
          RAB(I)=GM0(I)+A1*(FIM0(I)-FIB0(I))
 10     CONTINUE
 20     CONTINUE
        IT     =IT + 1
               VM1=VESML(GM1,N)
               CALL GAZPAR(IPR,U,P,T,RO,A,E,H,SE,VM,CAP,GM1,N,IT1)
               IF(IT1.EQ.0)GO TO 94
               T0=T
               R=RO
               R0=RO
               CALL SKPRAL(T)
               CALL SKOBAL(T)
               CALL FIMBR(R,VM1,GM1,FIM1,FIB1)
               H1=0.0D0
               ISHOD1=IT
               ISHOD2=IT
               ISHOD3=0
               DO 40 I=1,N
               FIM1(I)=FIM1(I)/U
               FIB1(I)=FIB1(I)/U
               FF(I)= RAB(I)-GM1(I)+A2*(FIM1(I)-FIB1(I))
               ZN=GM1(I)+A2*FIB1(I)
      IF(GM1(I).GT.1.0D-20)THEN
               F1(I)=1.0D0-RAB(I)/ZN-A2*FIM1(I)/ZN
                           ELSE
               F1(I)=-FF(I)
      ENDIF
               IF(DABS(F1(I)).GT.1.0D-50)H1=H1+F1(I)*F1(I)
               DG=(GM1(I)-GM2(I))*VM1
               IF(DABS(F1(I)).GT.EPS)THEN
                  ISHOD1=0
               ENDIF
               IF(DABS(FF(I)).GT.EPS*1.0d-3)THEN
                  ISHOD2=0
               ENDIF
               IF(DABS(DG).GT.EPS*1.0d-2)ISHOD3=0
 40            CONTINUE
               ISHOD=ISHOD1
               IF(ISHOD2.GT.ISHOD)ISHOD=ISHOD2
               IF(ISHOD3.GT.ISHOD)ISHOD=ISHOD3
               IF((IT.GE.ITHM.OR.ISHOD.GT.0).AND.IT.GT.1)GO TO 93
               IF(GM1(I).GE.1.0D-20)THEN
               BE=FIB1(1)/GM1(1)
               ELSE
               BE=1.0D0
               ENDIF
               DO 57 I=2,N
               IF(GM1(I).GE.1.0D-20)THEN
               DABSF=FIB1(I)/GM1(I)
                                    ELSE
               DABSF=0.0D0
               ENDIF 
               IF(BE.LT.DABSF) BE=DABSF
 57            CONTINUE
               BE=1.D0/(1.D0+A2*BE)
 59            CONTINUE
               DO 60 I=1,N
               GM2(I)=GM1(I) +BE*FF(I)
               IF(GM2(I).GT.0.D0) GO TO 60
               BE=BE*0.8D0
               GO TO 59
 60            CONTINUE
               VM2=VESML(GM2,N)
               CALL GAZPAR(IPR,U,P,T,RO,A,E,H,SE,VM,CAP,GM2,N,IT1)
               IF(IT1.EQ.0)GO TO 94
               T0=T
               R=RO 
               R0=R
               CALL SKPRAL(T)
               CALL SKOBAL(T)
               CALL FIMBR(R,VM2,GM2,FIM1,FIB1)
         S1=0.D0
         ZNV=0.D0
         ZNN=0.D0
         H2=0.0D0
             DO 78 I=1,N
               FIM1(I)=FIM1(I)/U
               FIB1(I)=FIB1(I)/U
 78          ZNV=ZNV+DABS(F1(I))
               DO 75 I=1,N
               ZN=GM2(I)+A2*FIB1(I)
      IF(GM1(I).GT.1.0D-20)THEN
               F2(I)=1.0D0-RAB(I)/ZN-A2*FIM1(I)/ZN
                           ELSE
               F2(I)=-FF(I)
      ENDIF
               IF(DABS(F2(I)).GT.1.0D-50)H2=H2+F2(I)*F2(I)
               QQ=1.0D0
c               IF(ZNV*F1(I).GT.1.0D-50)QQ=(F1(I)/ZNV)**2
               S1=S1+(F2(I)-F1(I))*F2(I)*QQ
               ZNN=ZNN+((F1(I)-F2(I))**2)*QQ
 75            CONTINUE
         IF(ZNN.GT.1.0D-80)GO TO 587
         A=5.0D-1
         B=5.0D-1
         GO TO 588
 587     A=S1/ZNN
         B=1.0D0-A
 588     ITOCH=0
         DO 85 I=1,N
         GM3(I)=A*GM1(I)+B*GM2(I)
         IF(GM3(I).LE.0.D0) ITOCH=1
 85      CONTINUE
         IF(ITOCH.EQ.1) GO TO 95
 91            CONTINUE
               H1=0.0D0
               DO 92 I=1,N
               GM2(I)=GM1(I)
               GM1(I)=GM3(I)
               ZN=GM1(I)+A2*FIB1(I)
 92            CONTINUE
c               IT=IT+1
               GO TO 20
 93            CONTINUE
               R0=RO
               T0=T
               RETURN
 94            CONTINUE
                ISHOD=0              
               RETURN

 95      C1=0.D0
         C2=0.D0
         DO 100 I=1,N
         C1=C1+F1(I)*F1(I)
 100     C2=C2+F2(I)*F2(I)
         IF(C1-C2) 110,110,105
 105        ITOCH=0
            DO 106 I=1,N
            GM3(I)=0.5D0*(GM3(I)+GM2(I))
            IF(GM3(I).LE.0.D0) ITOCH=1
 106        CONTINUE
            IF(ITOCH) 91,91,105
 110            ITOCH=0
                DO 111 I=1,N
                GM3(I)=0.5D0*(GM3(I)+GM1(I))
                IF(GM3(I).LE.0.D0) ITOCH=1
 111            CONTINUE
                IF(ITOCH) 91,91,110
         END
      SUBROUTINE GAZPAR(IPR,U,P,T,RO,A,E,H,S,VM,CAP,GM,KM,IT)
      IMPLICIT REAL*8(A-H,O-Z)
      DIMENSION GM(KM),HH(50),HHT(50),SS(50)
      COMMON /HIT/HIT(6,1)/SIS/SIS(6,1)
     */LOS/UZ,AM,AI,AE
	ITER=0
      RG=8.3144D0
	PI=3.1415926D0
      P00=101325.D0
      VM=0.0D0
      DO I=1,KM
      VM=VM+GM(I)
      ENDDO
      VM=1.D0/VM
      GO TO (10,20,30,40,50), IPR
c     RO-T
10    P=RO*RG/VM*T
      U=1.0D0
      GO TO 11
20    CONTINUE
C     P-T
      RO=P*VM/(RG*T)
      U=1.0D0
11    CONTINUE
      IT=1
      CALL SJHALL(T,HIT,KM,HH)
      CALL SJSALL(T,SIS,KM,SS)
      CALL SJHTAL(T,HIT,KM,HHT)
      H=0.0D0
	HT=0.0D0
	S=0.0D0
      DO I=1,KM
      HT=HT+GM(I)*HHT(I)
      H=H+GM(I)*HH(I)
      IF(GM(I).GT.0.0D0)S=S+GM(I)*(SS(I)-RG*DLOG(RO*RG*T*GM(I)/P00))
      ENDDO
	CAP=HT/(HT-RG/VM)
      A=DSQRT(CAP*P/RO)
      E=H-P/RO
      GO TO 100
 30   CONTINUE
c      RO-E
      T2=T
      U=1.0D0
      IT=0
 31   CONTINUE
      IT=IT+1
      T1=T2
      CALL SJHALL(T1,HIT,KM,HH)
      CALL SJHTAL(T1,HIT,KM,HHT)
      H=0.0D0
	HT=0.0D0
      DO I=1,KM
      HT=HT+GM(I)*HHT(I)
      H=H+GM(I)*HH(I)
      ENDDO
      E1=H-RG/VM*T1
      ET=HT-RG/VM
      FF=E1-E
      DT=FF/ET
      IF(DABS(DT).GT.100.D0)DT=100.D0*DT/DABS(DT)
      T2 = T1 - DT
      IF(DABS(DT).LE.1.0D-7)GO TO 32
     
      IF(IT.LE.100)GO TO 31
 32   CONTINUE
      T=T2
      P=RO*RG/VM*T
      CALL SJHALL(T,HIT,KM,HH)
      CALL SJSALL(T,SIS,KM,SS)
      CALL SJHTAL(T,HIT,KM,HHT)
      H=0.0D0
	HT=0.0D0
	S=0.0D0
      DO I=1,KM
      HT=HT+GM(I)*HHT(I)
      H=H+GM(I)*HH(I)
      IF(GM(I).GT.1.0D-20)THEN
      S=S+GM(I)*(SS(I)-RG*DLOG(RO*RG*T*GM(I)/P00))
      ENDIF
      ENDDO
      E=H-RG/VM*T
	CAP=HT/(HT-RG/VM)
      A=DSQRT(CAP*P/RO)
      GO TO 100
 40   CONTINUE
c      P-H
      T2=T
      U=1.0D0
      IT=0
 41   CONTINUE
      IT=IT+1
      T1=T2
      CALL SJHALL(T1,HIT,KM,HH)
      CALL SJHTAL(T1,HIT,KM,HHT)
      H1=0.0D0
	HT=0.0D0
      DO I=1,KM
      HT=HT+GM(I)*HHT(I)
      H1=H1+GM(I)*HH(I)
      ENDDO
      FF=H1-H
      DT=FF/HT
      IF(DABS(DT).GT.100.D0)DT=100.D0*DT/DABS(DT)
      ALFA=1.0D0
      IAL=0
 42   CONTINUE
      T2 = T1 - ALFA*DT
      IF(T2.LT.0.0D0)THEN
      IAL=IAL+1
      ALFA=0.5D0*ALFA
      IF(IAL.GT.50)GO TO 43
      GO TO 42
      ENDIF
      IF(DABS(FF/HT).LE.1.0D-5)GO TO 44
     
      IF(IT.LE.100)GO TO 41
 43    IT=0
      RETURN
 44   CONTINUE
      T=T2
      RO=P*VM/(RG*T)
      CALL SJSALL(T,SIS,KM,SS)
      CALL SJHTAL(T,HIT,KM,HHT)
	HT=0.0D0
	S=0.0D0
      DO I=1,KM
      HT=HT+GM(I)*HHT(I)
      IF(GM(I).GT.0.0D0)S=S+GM(I)*(SS(I)-RG*DLOG(RO*RG*T*GM(I)/P00))
      ENDDO
	CAP=HT/(HT-RG/VM)
      A=DSQRT(CAP*P/RO)
      E=H-RG/VM*T
      GO TO 100
 50   CONTINUE
c     Ro*U P+Ro*U**2 h+0.5*U**2
	RGU=8.3144D0
	T0=298.15D0
	VM=VESML(GM,KM)
	TT=T
	RG=RGU/VM
	IT=1
      EPT=1.D-11
	U1=U
  51  CONTINUE
	IER=IT
      U1S=U1
	P=AI-AM*U1
	T=U1*P/RG/AM
      RO=P/(RG*T)
      CALL SJHALL(T,HIT,KM,HH)
      CALL SJHTAL(T,HIT,KM,HHT)
      H=0.0D0
	HT=0.0D0
      DO I=1,KM
      HT=HT+GM(I)*HHT(I)
      H=H+GM(I)*HH(I)
      ENDDO
	FF = (H-AE+UZ**2/2.D0)/(U1-UZ)+0.5D0*(U1+UZ)
 	HU=HT*(AI-2.D0*U1*AM)/RG/AM
	DF=(HU-(H-AE+UZ**2/2.D0)/(U1-UZ))/(U1-UZ)+0.5D0
      DU=FF/DF
      DUU=DU
c      IF(DABS(DUU).GT.100.)DUU=DUU/DABS(DUU)*100.
      U1=U1-DUU
52    IF(U1.GT.0.0D0.AND.U1.LT.UZ)GO TO 53
      U1=(U1+U1S)/2
      GO TO 52
53    CONTINUE
      IF(DABS(DU/U1).LE.EPT) GO TO 55
      IT=IT+1
      IF(IT.LE.101) GO TO 51
      IT=0
55    CONTINUE
	P=AI-AM*U1
	T=U1*P/RG/AM
      RO=P/(RG*T)
      RT=-RO/T
      RP=RO/P
	IF(T.LE.10.)IT=0
      CALL SJSALL(T,SIS,KM,SS)
      CALL SJHALL(T,HIT,KM,HH)
      CALL SJHTAL(T,HIT,KM,HHT)
      H=0.0D0
	HT=0.0D0
      S=0.0D0
      DO I=1,KM
      HT=HT+GM(I)*HHT(I)
      H=H+GM(I)*HH(I)
      IF(GM(I).GT.0.0D0)S=S+GM(I)*(SS(I)-RGU*DLOG(RO*RGU*T*GM(I)/P00))      
      ENDDO
      E=H-RG*T
	CAP=HT/(HT-RG)
      A=DSQRT(CAP*P/RO)
	U=U1
 100  CONTINUE
	RETURN
      END

         SUBROUTINE HKOF(KM,F,HIT)
         IMPLICIT REAL*8 (A-H,O-Z)
         DIMENSION F(13,KM),HIT(6,KM)
         COMMON /ITIPV/ITIPV(1)
         DO 10 II=1,KM
         DO JJ = 1,ITIPV(II)
            I = II + KM*(JJ-1)
         HIT(1,I)=F(4,I)-F(5,I)-1.D4*F(9,I)
         HIT(2,I)=-2.D4*F(8,I)
         HIT(3,I)=1.D4*F(7,I)
         HIT(4,I)=1.D4*F(10,I)
         HIT(5,I)=2.D4*F(11,I)
         HIT(6,I)=3.D4*F(12,I)
         ENDDO
 10      CONTINUE
         RETURN
         END
         SUBROUTINE SKOF(KM,F,SIS)
         IMPLICIT REAL*8 (A-H,O-Z)
         DIMENSION F(13,KM),SIS(6,KM)
         COMMON /ITIPV/ITIPV(1)
         DO 10 II=1,KM
         DO JJ = 1,ITIPV(II)
            I = II + KM*(JJ-1)  
         SIS(1,I)=F(6,I)+F(7,I)
         SIS(2,I)=F(7,I)
         SIS(3,I)=-F(8,I)
         SIS(4,I)=2.0D0*F(10,I)
         SIS(5,I)=3.0D0*F(11,I)
         SIS(6,I)=4.0D0*F(12,I)
         ENDDO
 10      CONTINUE
         RETURN
         END
         SUBROUTINE MUKOF(KM,HIT,SIS,MIT)
         IMPLICIT REAL*8 (A-H,O-Z)
         REAL*8    HIT(6,KM),SIS(6,KM),MIT(7,KM)
         COMMON /ITIPV/ITIPV(1)
         DO 10 II=1,KM
         DO JJ = 1,ITIPV(II)
            I = II + KM*(JJ-1)
         MIT(1,I)=HIT(1,I)
         MIT(2,I)=-1.D4*SIS(2,I)
         MIT(3,I)= HIT(2,I)-1.D4*SIS(3,I)
         MIT(4,I)=HIT(3,I)-1.D4*SIS(1,I)
         MIT(5,I)=HIT(4,I)-1.D4*SIS(4,I)
         MIT(6,I)=HIT(5,I)-1.D4*SIS(5,I)
         MIT(7,I)=HIT(6,I)-1.D4*SIS(6,I)
         ENDDO
 10      CONTINUE
         RETURN
         END
         SUBROUTINE MUTALL(T,MIT,KM,MJ)
         IMPLICIT REAL*8 (A-H,O-Z)
         REAL*8    MIT(7,KM),MJ(KM)
         COMMON /DIAPAZON/ TMAX2(1)/ITIPV/ITIPV(1)
         COMMON /TMINT/ TMIN(1) /TMAXT/ TMAX(1)                  
         X=T*1.D-4
         XX=X*DLOG(X)
         DO 10 J=1,KM
         IF(T.LE.TMAX2(J).OR.ITIPV(J).EQ.1)THEN
              I=J
                          ELSE
              I=J+KM
         ENDIF
         IF(T.GE.TMIN(J).AND.T.LE.TMAX(J))THEN   
         MJ(J)=((( MIT(7,I)*X+MIT(6,I))*X  + MIT(5,I))*X + MIT(4,I))*X+
     +             MIT(3,I)/X+ MIT(2,I)*XX+ MIT(1,I)
         ELSE    
         IF(T.LT.TMIN(J))Y=TMIN(J)*1.0D-4
         IF(T.GT.TMAX(J))Y=TMAX(J)*1.0D-4
         YY=Y*DLOG(Y)
         G0   =((( MIT(7,I)*Y+MIT(6,I))*Y  + MIT(5,I))*Y + MIT(4,I))*Y+
     +             MIT(3,I)/Y+ MIT(2,I)*YY+ MIT(1,I)
         S0=-((( 4.0D0*MIT(7,I)*Y+3.0D0*MIT(6,I))*Y+2.0D0*MIT(5,I))*Y+
     +          MIT(4,I)-MIT(3,I)/Y/Y+MIT(2,I)*(DLOG(Y)+1.0D0))*1.0D-4
         CP=-(((12.0D0*MIT(7,I)*Y+6.0D0*MIT(6,I))*Y+2.0D0*MIT(5,I))*Y+
     +          2.0D0*MIT(3,I)/Y/Y+MIT(2,I))*1.0D-4
         MJ(J)=G0+CP*(X-Y-X*DLOG(X/Y))*1.0D4-S0*(X-Y)*1.0D4
         ENDIF
 10      CONTINUE
         RETURN
         END
         SUBROUTINE SJHALL(T,HIT,KM,SJ)
         IMPLICIT REAL*8 (A-H,O-Z)
         DIMENSION HIT(6,1),SJ(KM)
         COMMON /DIAPAZON/ TMAX2(1) /ITIPV/ITIPV(1)
         COMMON /TMINT/ TMIN(1) /TMAXT/ TMAX(1)                  
         X=T*1.D-4
         DO 10 J=1,KM
         IF(T.LE.TMAX2(J).OR.ITIPV(J).EQ.1)THEN
              I=J
                          ELSE
              I=J+KM
         ENDIF
         IF(T.GE.TMIN(J).AND.T.LE.TMAX(J))THEN   
         SJ(J)=((( HIT(6,I)*X+HIT(5,I))*X  + HIT(4,I))*X + HIT(3,I))*X+
     +             HIT(2,I)/X  + HIT(1,I)
                          ELSE
         IF(T.LT.TMIN(J))Y=TMIN(J)*1.0D-4
         IF(T.GT.TMAX(J))Y=TMAX(J)*1.0D-4
c         WRITE(6,*) 'J=',J,'T=',T,'Y=',Y
c         WRITE(6,*) 'TMI=',TMIN(J),'TMA=',TMAX(J)
         H0   =((( HIT(6,I)*Y+HIT(5,I))*Y  + HIT(4,I))*Y + HIT(3,I))*Y+
     +             HIT(2,I)/Y  + HIT(1,I)
         CP   =(((4.D0*HIT(6,I)*Y+3.D0*HIT(5,I))*Y+2.D0*HIT(4,I))*Y +
     +              HIT(3,I)    - HIT(2,I)/Y/Y)*1.D-4
         SJ(J)=H0+CP*(X-Y)*1.0D4
         ENDIF
 10      CONTINUE
         RETURN
         END
         SUBROUTINE SJHTAL(T,HIT,KM,SJ)
         IMPLICIT REAL*8 (A-H,O-Z)
         DIMENSION HIT(6,KM),SJ(KM)
         COMMON /DIAPAZON/ TMAX2(1) /ITIPV/ITIPV(1)
         COMMON /TMINT/ TMIN(1) /TMAXT/ TMAX(1)                  
         X=T*1.D-4
         X1=1.D0/( X*X)
         DO 10 J=1,KM
         IF(T.LE.TMAX2(J).OR.ITIPV(J).EQ.1)THEN
              I=J
                          ELSE
              I=J+KM
         ENDIF
         IF(T.GE.TMIN(J).AND.T.LE.TMAX(J))THEN   
         SJ(J)=(((4.D0*HIT(6,I)*X+3.D0*HIT(5,I))*X+2.D0*HIT(4,I))*X +
     +              HIT(3,I)    - HIT(2,I)*X1 )*1.D-4
                          ELSE
         IF(T.LT.TMIN(J))Y=TMIN(J)*1.0D-4
         IF(T.GT.TMAX(J))Y=TMAX(J)*1.0D-4
         SJ(J)=(((4.D0*HIT(6,I)*Y+3.D0*HIT(5,I))*Y+2.D0*HIT(4,I))*Y +
     +              HIT(3,I)    - HIT(2,I)/Y/Y)*1.D-4
         ENDIF
 10      CONTINUE
         RETURN
         END
         SUBROUTINE SJHTTL(T,HIT,KM,SJ)
         IMPLICIT REAL*8 (A-H,O-Z)
         DIMENSION HIT(6,KM),SJ(KM)
         COMMON /DIAPAZON/ TMAX2(1) /ITIPV/ITIPV(1)
         COMMON /TMINT/ TMIN(1) /TMAXT/ TMAX(1)                  
         X=T*1.D-4
         X1=1.D0/( X*X)
         DO 10 J=1,KM
         IF(T.LE.TMAX2(J).OR.ITIPV(J).EQ.1)THEN
              I=J
                          ELSE
              I=J+KM
         ENDIF
         IF(T.GE.TMIN(J).AND.T.LE.TMAX(J))THEN   
         SJ(J)=((12.D0*HIT(6,I)*X+6.D0*HIT(5,I))*X+2.D0*HIT(4,I)+
     +                        2.D0*HIT(2,I)*X1/X)*1.D-8
                          ELSE
         IF(T.LT.TMIN(J))Y=TMIN(J)*1.0D-4
         IF(T.GT.TMAX(J))Y=TMAX(J)*1.0D-4
         SJ(J)=((12.D0*HIT(6,I)*Y+6.D0*HIT(5,I))*Y+2.D0*HIT(4,I)+
     +                        2.D0*HIT(2,I)/Y**3)*1.D-8
         ENDIF
 10      CONTINUE
         RETURN
         END
         SUBROUTINE SJSALL(T,SIS,KM,SS)
         IMPLICIT REAL*8 (A-H,O-Z)
         DIMENSION SIS(6,KM),SS(KM)
         COMMON /DIAPAZON/ TMAX2(1) /ITIPV/ITIPV(1)
         COMMON /TMINT/ TMIN(1) /TMAXT/ TMAX(1)                  
         X=T*1.D-4
         X1=1.0D0/(X*X)
         DLX=DLOG(X)
         DO 10 J=1,KM
         IF(T.LE.TMAX2(J).OR.ITIPV(J).EQ.1)THEN
              I=J
                          ELSE
              I=J+KM
         ENDIF
         IF(T.GE.TMIN(J).AND.T.LE.TMAX(J))THEN   
         SS(J)=((SIS(6,I)*X+SIS(5,I))*X+SIS(4,I))*X+SIS(3,I)*X1+
     +           SIS(2,I)*DLX+SIS(1,I)
                          ELSE
         IF(T.LT.TMIN(J))Y=TMIN(J)*1.0D-4
         IF(T.GT.TMAX(J))Y=TMAX(J)*1.0D-4
         S0=(( SIS(6,I)*Y+SIS(5,I))*Y+SIS(4,I))*Y+SIS(3,I)/Y/Y+
     +            SIS(2,I)*DLOG(Y)+SIS(1,I)
         CP=((3.0D0*SIS(6,I)*Y+2.0D0*SIS(5,I))*Y+SIS(4,I)-
     *    2.0D0*SIS(3,I)/Y**3+SIS(2,I)/Y)*Y     
         SS(J)=S0+CP*DLOG(X/Y)
         ENDIF
 10      CONTINUE
         RETURN
         END
         SUBROUTINE SJSTAL(T,SIS,KM,DS)
         IMPLICIT REAL*8 (A-H,O-Z)
         DIMENSION SIS(6,KM),DS(KM)
         COMMON /DIAPAZON/ TMAX2(1) /ITIPV/ITIPV(1)
         COMMON /TMINT/ TMIN(1) /TMAXT/ TMAX(1)                  
         X=T*1.D-4
         X1=1.0D0/(X*X)
         DO 10 J=1,KM
         IF(T.LE.TMAX2(J).OR.ITIPV(J).EQ.1)THEN
              I=J
                          ELSE
              I=J+KM
         ENDIF
         IF(T.GE.TMIN(J).AND.T.LE.TMAX(J))THEN   
         DS(J)=((3.0D0*SIS(6,I)*X+2.0D0*SIS(5,I))*X+SIS(4,I)-
     *    2.0D0*SIS(3,I)*X1/X+SIS(2,I)/X)*1.D-4
                          ELSE
         IF(T.LT.TMIN(J))Y=TMIN(J)*1.0D-4
         IF(T.GT.TMAX(J))Y=TMAX(J)*1.0D-4
         CP=((3.0D0*SIS(6,I)*Y+2.0D0*SIS(5,I))*Y+SIS(4,I)-
     *    2.0D0*SIS(3,I)/Y**3+SIS(2,I)/Y)*Y
         DS(J)=CP/T        
         ENDIF
 10      CONTINUE
         RETURN
         END
      SUBROUTINE SKPRAL(T)
      IMPLICIT REAL*8(A-H,O-Z)
      COMMON /SIR/ SIR(3,1) /SKP/ SKPRM(1) /NNN/ KM,KR,NA
	T0=800.0D0
	IF(T.GE.T0)THEN
      DO  J=1,KR
      SKPRM(J)=SIR(1,J)*(T**SIR(2,J))*DEXP(-SIR(3,J)/T)
      ENDDO
	                ELSE
      DO  J=1,KR
      SKP=SIR(1,J)*(T0**SIR(2,J))*DEXP(-SIR(3,J)/T0)
	SKPRM(J)=SKP*T/T0
      ENDDO
	ENDIF
      RETURN
      END
         SUBROUTINE SKOBAL(T)
         IMPLICIT REAL*8 (A-H,O-Z)
         REAL*8 MIT,MJ(100)
         COMMON /NNN/ KM,KR,NA /MMM/ MM(23,1) /ANU/ANU(20,1)/IOBR/IOBR 
         COMMON /SKP/ SP(1) /SOR/ SOR(3,1) /SKM/ SM(1) /MIT/ MIT(7,1)
         R0=8.3144D0
         IPR=IOBR
         GO TO (100,200), IPR
 100     DLR=DLOG(R0*T/1.01325D5)
         CALL MUTALL(T,MIT,KM,MJ)
         DO 1000 J=1,KR
         SM(J) = 0.0D0
         NG=MM(1,J)
	   N=MM(2,J)
         NO=MM(3,J)
         IF(NO.EQ.1) GO TO 1000
         I1=MM(4,J)
         I2=MM(5,J)
         I3=MM(6,J)
         I4=MM(7,J)
         I5=MM(8,J)
         I6=MM(9,J)
         GO TO (1,2,3,4,5,6,7,8,9,10,11,13,13,13,13,13,13,13),NG
  1      CONTINUE
         RAB=(MJ(I1)+MJ(I2)+MJ(I3)-
     *        MJ(I4)-MJ(I5)-MJ(I6))/(R0*T)
         DR=0.D0
         GO TO 999
C_______________________________________________________________________
  2      CONTINUE
         RAB=(MJ(I1)+MJ(I2)-MJ(I4)-MJ(I5))/(R0*T)
         DR= 0.D0
         GO TO 999
C_______________________________________________________________________
  3      CONTINUE
         RAB=(MJ(I1)+MJ(I2)+MJ(I3)-MJ(I4)-MJ(I5))/(R0*T)
         DR=1.D0
         GO TO 999
C_______________________________________________________________________
  4      CONTINUE
         RAB=(MJ(I1)+MJ(I2)-MJ(I4))/(R0*T)
         DR=1.D0
         GO TO 999
C_______________________________________________________________________
  5      CONTINUE
         RAB=(MJ(I1)+MJ(I2)+MJ(I3)-MJ(I4))/(R0*T)
         DR=2.D0
         GO TO 999
C_______________________________________________________________________
  6      CONTINUE
         RAB=(MJ(I1)+MJ(I2)-MJ(I4)-MJ(I5)-MJ(I6))/(R0*T)
         DR=-1.D0
         GO TO 999
C_______________________________________________________________________
  7      CONTINUE
         RAB=(MJ(I1)-MJ(I4)-MJ(I5))/(R0*T)
         DR=-1.D0
         GO TO 999
C_______________________________________________________________________
  8      CONTINUE
         RAB=(MJ(I1)+MJ(I2)-MJ(I4)-MJ(I5))/(R0*T)
         DR=0.D0
         GO TO 999
  9      CONTINUE
         RAB=(MJ(I1)+MJ(I2)-MJ(I4))/(R0*T)
         DR=1.D0
         GO TO 999
 10      CONTINUE
         RAB=(MJ(I1)-MJ(I4)-MJ(I5)-MJ(I6))/(R0*T)
         DR=-2.D0
         GO TO 999
 11      CONTINUE
         RAB=(MJ(I1)-MJ(I4)-MJ(I5))/(R0*T)
         DR=-1.D0
         GO TO 999
 13      CONTINUE
	   RAB=0.0D0
	   DR=0.0D0
	   DO I=1,N	
	   IM=MM(3+I,J)
	IF(IM.GT.0)THEN
         IF(I.LE.N/2)THEN
	   RAB=RAB+ANU(I,J)*MJ(IM)
	   DR=DR+ANU(I,J)
				   ELSE
	   RAB=RAB-ANU(I,J)*MJ(IM)
	   DR=DR-ANU(I,J)
	   ENDIF
	ENDIF
	   ENDDO
	   RAB=RAB/(R0*T)	
  999 CONTINUE
         SSS =  - DR*DLR - RAB
         IF(SSS.LT.-400.0D0) SSS = - 400.0D0
         IF(SSS.GT. 200.0D0) SSS =   200.0D0

         SM(J) = SP(J)*DEXP(SSS)
1000    CONTINUE
         GO TO 300
  200    CONTINUE
 	T0=300.0D0
	IF(T.GE.T0)THEN
      DO  J=1,KR
      SM(J)=SOR(1,J)*(T**SOR(2,J))*DEXP(-SOR(3,J)/T)
      ENDDO
	                ELSE
      DO  J=1,KR
      SKP=SOR(1,J)*(T0**SOR(2,J))*DEXP(-SOR(3,J)/T0)
	SM(J)=SKP*T/T0
      ENDDO
	ENDIF        
 300    CONTINUE
         RETURN
         END
          SUBROUTINE FIMBR(R,VM,Y1,FM,FB)
          IMPLICIT REAL*8(A-H,O-Z)
          COMMON /NNN/ KM,KR,NA  /SKP/ SP(1)  /SKM/ SM(1)
     *           /MMM/ MM(23,1)/ANU/ANU(20,1)
          DIMENSION  FM(1),FB(1),Y1(1),Y(120)
           R2=R*R
           Y(KM+1)=1.D0/VM
           DO 50 I=1,KM
           Y(I)=Y1(I)
	If(Y(I).LE.1.0D-30)Y(I)=0.0D0
           FM(I)=0.D0
  50       FB(I)=0.D0
                           DO 1000 J=1,KR
                           NG=MM(1,J)
                           N=MM(2,J)
                           NO=MM(3,J)
                           I1=MM(4,J)
                           I2=MM(5,J)
                           I3=MM(6,J)
                           I4=MM(7,J)
                           I5=MM(8,J)
                           I6=MM(9,J)
           GO TO(1,2,3,4,5,6,7,8,9,10,10,13,13,13,13,13,13,13),NG
C
C   PEAKCII   A  = B+C+D (NG=10);   A = B + C  (NG=11)
C
 10        WP=SP(J)*Y(I1)
           FB(I1)=FB(I1)+WP
           FM(I4)=FM(I4)+WP
           FM(I5)=FM(I5)+WP
           IF(NG.EQ.10) FM(I6)=FM(I6)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*R*Y(I4)*Y(I5)
           IF(NG.EQ.10) WM=WM*R*Y(I6)
           FM(I1)=FM(I1)+WM
           FB(I4)=FB(I4)+WM
           FB(I5)=FB(I5)+WM
           IF(NG.EQ.10) FB(I6)=FB(I6)+WM
           GO TO 1000
 1         WP=SP(J)*R2*Y(I1)*Y(I2)*Y(I3)
C
C   PEAKCII   A + B + C = D + E + F  (NG=1)
C
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FB(I3)=FB(I3)+WP
           FM(I4)=FM(I4)+WP
           FM(I5)=FM(I5)+WP
           FM(I6)=FM(I6)+WP
           IF( NO.EQ.1) GO TO 1000
           WM=SM(J)*R2*Y(I4)*Y(I5)*Y(I6)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FM(I3)=FM(I3)+WM
           FB(I4)=FB(I4)+WM
           FB(I5)=FB(I5)+WM
           FB(I6)=FB(I6)+WM
           GO TO 1000
C
C   PEAKCII   A + B + M(C) = D + E + M(C)    (NG=2)
C
 2         WP=SP(J)*R2*Y(I1)*Y(I2)*Y(I3)
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FM(I4)=FM(I4)+WP
           FM(I5)=FM(I5)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*R2*Y(I4)*Y(I5)*Y(I6)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FB(I4)=FB(I4)+WM
           FB(I5)=FB(I5)+WM
           GO TO 1000
C
C   PEAKCII   A + B + C = D + E   (NG=3)
C
 3         WP=SP(J)*R2*Y(I1)*Y(I2)*Y(I3)
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FB(I3)=FB(I3)+WP
           FM(I4)=FM(I4)+WP
           FM(I5)=FM(I5)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*R*Y(I4)*Y(I5)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FM(I3)=FM(I3)+WM
           FB(I4)=FB(I4)+WM
           FB(I5)=FB(I5)+WM
           GO TO 1000
C
C   PEAKCIJa  A + B + C(M) = D + C(M)      (NG=4)
C
 4         WP=SP(J)*R2*Y(I1)*Y(I2)*Y(I3)
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FM(I4)=FM(I4)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*R*Y(I4)*Y(I5)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FB(I4)=FB(I4)+WM
           GO TO 1000
C
C   PEAKCIJa  A + B + C = D      (NG=5)
C
 5         WP=SP(J)*R2*Y(I1)*Y(I2)*Y(I3)
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FB(I3)=FB(I3)+WP
           FM(I4)=FM(I4)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*Y(I4)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FM(I3)=FM(I3)+WM
           FB(I4)=FB(I4)+WM
           GO TO 1000
C
C   PEAKCIJa  A + B = C + D + E            (NG=6)
C
 6         WP=SP(J)*R*Y(I1)*Y(I2)
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FM(I4)=FM(I4)+WP
           FM(I5)=FM(I5)+WP
           FM(I6)=FM(I6)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*R2*Y(I4)*Y(I5)*Y(I6)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FB(I4)=FB(I4)+WM
           FB(I5)=FB(I5)+WM
           FB(I6)=FB(I6)+WM
           GO TO 1000
C
C   PEAKCII  A + E(M) = C + D + E(M)      (NG=7)
C
 7         WP=SP(J)*R*Y(I1)*Y(I2)
           FB(I1)=FB(I1)+WP
           FM(I4)=FM(I4)+WP
           FM(I5)=FM(I5)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*R2*Y(I4)*Y(I5)*Y(I6)
           FM(I1)=FM(I1)+WM
           FB(I4)=FB(I4)+WM
           FB(I5)=FB(I5)+WM
           GO TO 1000
C
C   PEAKCII  A + B = C + D       (NG=8)
C
 8         WP=SP(J)*R*Y(I1)*Y(I2)
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FM(I4)=FM(I4)+WP
           FM(I5)=FM(I5)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*R*Y(I4)*Y(I5)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FB(I4)=FB(I4)+WM
           FB(I5)=FB(I5)+WM
           GO TO 1000
C
C   PEAKCII   A + B = C       (NG=9)
C
 9         WP=SP(J)*R*Y(I1)*Y(I2)
           FB(I1)=FB(I1)+WP
           FB(I2)=FB(I2)+WP
           FM(I4)=FM(I4)+WP
           IF(NO.EQ.1) GO TO 1000
           WM=SM(J)*Y(I4)
           FM(I1)=FM(I1)+WM
           FM(I2)=FM(I2)+WM
           FB(I4)=FB(I4)+WM
           GO TO 1000
C
C   PEAKCII   SUM(NUP*M) = SUM(NUM*M)       (NG=13)
C
 13        CONTINUE
		 WP=SP(J)
		 WM=SM(J)
 	DO	I=1,N/2
	IM=MM(3+I,J)
	IF(IM.GT.0)THEN
	ANU1=ANU(I,J)
	IF(NG.EQ.14)ANU1=1.0D0
	IF(NG.EQ.15.AND.I.EQ.1)ANU1=0.25D0
	IF(NG.EQ.15.AND.I.EQ.2)ANU1=1.5D0
	YY=Y(IM)*R
	Y0=1.0D-10
	IF(YY.GT.Y0)THEN
	     ANU2=ANU1*DLOG(YY)  
	     IF(ANU1.GT.0.D0.AND.ANU2.GE.100.)ANU2=100.
	ELSE
	        IF(ANU1.LT.0.0D0)THEN
	           YY=Y1(IM)*R
	           ANU2=-ANU1*DLOG(YY/Y0**2)
	        ELSE
	            Y01=DEXP(-21.0D0/ANU1)
	            IF(YY.LT.Y01)THEN
	                WP=0.0D0
	                ANU2=1.0D0
	            ELSE
	                ANU2=ANU1*DLOG(YY)  
	            ENDIF
	         ENDIF
	ENDIF
	WP=WP*DEXP(ANU2)
	ENDIF
	IM=MM(3+N/2+I,J)
	IF(IM.GT.0)THEN
	ANU1=ANU(N/2+I,J)
	IF(NG.EQ.14)ANU1=1.0D0
	IF(NG.EQ.15)ANU1=1.0D0
	YY=Y(IM)*R
	IF(YY.GT.Y0)THEN
	    ANU2=ANU1*DLOG(YY)  
	    IF(ANU1.GT.0.D0.AND.ANU2.GE.100.)ANU2=100.
	ELSE
	    IF(ANU1.LT.0.0D0)THEN
              YY=Y1(IM)*R
	        ANU2=-ANU1*DLOG(YY/Y0**2)
	    ELSE
	        Y01=DEXP(-21.0D0/ANU1)
	        IF(YY.LT.Y01)THEN
	            WM=0.0D0
	            ANU2=1.0D0
	        ELSE
	            ANU2=ANU1*DLOG(YY)  
	        ENDIF
	    ENDIF
	ENDIF
 	WM=WM*DEXP(ANU2)
	ENDIF
	ENDDO
c	DW=WM/WP
c	IF(DW.GE.0.9999D0.AND.DW.LE.1.0001D0)THEN
c	continue
c	GO TO 1000
c	ENDIF
		 WP=WP/R	
		 WM=WM/R	
           DO	I=1,N/2
		 IM=MM(3+I,J)
	IF(IM.GT.0)THEN
	     IF(ANU(I,J).GT.0.0D0)THEN
		 FB(IM)=FB(IM)+ANU(I,J)*WP
		 IF(NO.EQ.0)FM(IM)=FM(IM)+ANU(I,J)*WM
	     ELSE
		 IF(NO.EQ.0)FB(IM)=FB(IM)-ANU(I,J)*WM
		 FM(IM)=FM(IM)-ANU(I,J)*WP
	     ENDIF
	ENDIF
		 IM=MM(3+N/2+I,J)
	IF(IM.GT.0)THEN
           IF(ANU(N/2+I,J).GT.0.0D0)THEN
		 FM(IM)=FM(IM)+ANU(N/2+I,J)*WP
	     IF(NO.EQ.0)FB(IM)=FB(IM)+ANU(N/2+I,J)*WM
	     ELSE
		 IF(NO.EQ.0)FM(IM)=FM(IM)-ANU(N/2+I,J)*WM
	     FB(IM)=FB(IM)-ANU(N/2+I,J)*WP
	     ENDIF 
	ENDIF
	     ENDDO
 1000      CONTINUE
c          DO J=1,KM
c          IF(FM(J).LT.0.0D0.OR.FB(J).LT.0.D0)THEN
c          IIIII=1
c          ENDIF
c          ENDDO
           RETURN
           END
         DOUBLE PRECISION FUNCTION VESML(ALF,KM)
C____________________________________________________________________*
C      PODPPOGPAMMA B[ChICLEHIJa MOLEKULJaPHOGO BECA CMESI              *
C____________________________________________________________________*
         IMPLICIT REAL*8(A-H,O-Z)
         DIMENSION ALF(KM)
         S=0.D0
         DO 1 I=1,KM
 1       S=S+ALF(I)
         VESML=1.D0/S
         RETURN
         END

C__________________________________________________________________*
C Џ®¤Їа®Ја ¬¬  ўў®¤  вҐа¬®¤Ё­ ¬ЁзҐбЄЁе ¤ ­­ле                      *
C                                                                  *
C__________________________________________________________________*
      SUBROUTINE VVODD(NA,KM,LPORK,NAZ,LAM,F,ALF,NU,MU)
      IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
      REAL*8 MU(KM),LAMB(50,NMK),LAM(NA,KM)
      character*16 NAZ(KM+1),SIM
      REAL*4 R(40)
      DIMENSION LPORK(KM),F(13,NMK*NMP),NU(NA)
      DIMENSION ALF(KM),NNA(NMA)
      COMMON /DIAPAZON/ TMAX2(NMK)/ITIPV/ITIPV(NMK)
      COMMON /TMINT/ TMIN(NMK) /TMAXT/ TMAX(NMK)                  
      COMMON /KEYERROR/KEYERROR
      DATA SIM/'               M'/
C  ‘зЁвлў ­ЁҐ ¤ ­­ле Ё§ д ©«  TERMO
      KEYERROR = 0
      NM=KM-NA+1
      kk=0
      DO 20 I=1,KM
	DO K=1,50
	LAMB(K,I)=0.0D0
	ENDDO
       READ(5,*,end=100) LPORK(I),NAZ(I),F(1,I)  
       READ(5,*,end=100) (LAMB(LL,I),LL=1,NA)
       READ(5,*,end=100) (F(LL,I),LL=3,5)
       READ(5,*,end=100) ITIPV(I)
       WRITE(6,*) NAZ(I),' - ',F(1,I) 
      IF(ITIPV(i).EQ.0)THEN
          WRITE(6,*) '****** ITIPV = 0 !!!! I=',I
          STOP
      ENDIF
       TMIN(I)=1000000000.D0
       TMAX(I)=0.0D0
      DO NN=1,ITIPV(I)
       READ(5,*,end=100) (F(LL,I+KM*(NN-1)),LL=6,12),TMIN1,TMAX1
       WRITE(6,*) (F(LL,I+KM*(NN-1)),LL=2,12),TMIN1,TMAX1
       IF(TMIN(I).GT.TMIN1)TMIN(I)=TMIN1
       IF(TMAX(I).LT.TMAX1)TMAX(I)=TMAX1
      ENDDO
      IF(ITIPV(I).GT.1)THEN
      DO II=1,5
      F(II,I+KM)=F(II,I)
      ENDDO
      ENDIF
      TMAX2(I)=TMIN1
  20   CONTINUE
      NAZ(KM+1)=SIM
      IF(NA.GT.0)THEN
	J=0
	DO K=1,NA
      DO I=1,KM
	IF(LAMB(K,I).NE.0.0D0)THEN
	J=J+1
	NNA(J)=K
	GO TO 60
	ENDIF
	ENDDO
 60   CONTINUE
	ENDDO
	NA=J
      DO  KK = 1,NA
       DO I = 1,KM
       J=NNA(KK)
       LAM(KK,I) = LAMB(J,I)
       ENDDO
      ENDDO
      ENDIF
C
C  FROM Gurvich TO [Dj, Mol, K]
C
      DO 50  II=1,KM
         DO JJ = 1,ITIPV(II)
            I = II + KM*(JJ-1)
      F(1,I)=F(1,I)*1.0D-3
      DO 40  K=2,5
 40   F(K,I)=F(K,I)*1.0D0
      DO 45 K=6,13
 45   F(K,I)=F(K,I)*1.0D0
         ENDDO
 50   CONTINUE
      DO I=1,KM
         MU(I) = F(1,I)
      ENDDO
      RETURN
 100  WRITE(6,111)
 111  FORMAT(1X,'*** ERROR BUFM ***')
      STOP
      END
      SUBROUTINE CONTROL_TD(F)
      IMPLICIT REAL*8 (A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
      REAL*8     MJ,MIT,F(13,1)
      Character*16 NAZ
      DIMENSION H(NMK),HT(NMK),S(NMK),MJ(NMK)
      COMMON /NNN/KM,KR,NA /SMU/SMU(1) /NAZ/ NAZ(1)
     */HIT/ HIT(6,1)  /MIT/ MIT(7,1)   /SIS/ SIS(6,1)
      COMMON /DIAPAZON/ TMAX2(1) /ITIPV/ITIPV(1)
C************************************************************
       open (2,file='cont_td.res',access='sequential')
       DO J=1,KM
       WRITE(2,*) ' NAME : ', NAZ(j)
	T1=298.15D0
            CALL SJHALL(T1,HIT,KM,H)
            CALL SJHTAL(T1,HIT,KM,HT)
            CALL SJSALL(T1,SIS,KM,S)
            CALL MUTALL(T1,MIT,KM,MJ)
	FLN=35.0D0
	F6=S(J)	- FLN*(1.0D0+DLOG(0.029815D0))	   
	WRITE(2,*) 'H298=',H(J),'CP298=',HT(J),'S298=',S(J),'F6=',F6	        
	 WRITE(2,*) '       T          HT          S          H        F'
            H00 = F(4,J) - F(5,J)
            T1=100.0D0
            IPR=0
           DO I = 1,101
 111       CONTINUE
            IF(T1.LE.TMAX2(J).OR.IPR.EQ.1) THEN
            CALL SJHALL(T1,HIT,KM,H)
            CALL SJHTAL(T1,HIT,KM,HT)
            CALL SJSALL(T1,SIS,KM,S)
            CALL MUTALL(T1,MIT,KM,MJ)
      WRITE(2,1102) T1,HT(j),S(j),H(j)-H00,-(MJ(j)-H00)/T1
                                           ELSE
            IPR=1
            TT=TMAX2(J)-0.01D0
            CALL SJHALL(Tt,HIT,KM,H)
            CALL SJHTAL(Tt,HIT,KM,HT)
            CALL SJSALL(Tt,SIS,KM,S)
            CALL MUTALL(Tt,MIT,KM,MJ)
      WRITE(2,1102) Tt,HT(j),S(j),H(j)-H00,-(MJ(j)-H00)/TT
            TT=TMAX2(J)+0.01D0
            CALL SJHALL(Tt,HIT,KM,H)
            CALL SJHTAL(Tt,HIT,KM,HT)
            CALL SJSALL(Tt,SIS,KM,S)
            CALL MUTALL(Tt,MIT,KM,MJ)
      WRITE(2,1102) Tt,HT(j),S(j),H(j)-H00,-(MJ(j)-H00)/TT
           GO TO 111
           ENDIF
           T1=T1+100.0D0
           ENDDO
 1102 FORMAT(1X,1PE12.5,1X,10(E15.8,1X))
          ENDDO
C************************************************************
         CLOSE(2)
         RETURN
         END
          SUBROUTINE VVODR(KM,KR,LPORK,NAZ,SIR,SOR,MM,ANU)
          IMPLICIT REAL*8(A-H,O-Z)
          DIMENSION LPORK(KM),SIR(3,KR),SOR(3,KR),MM(23,KR),ANU(20,KR)
          CHARACTER*16  NAZ(KM+1),NAZM
	    INTEGER KK(18)/6,6,6,6,6,6,6,6,6,6,6,6,4,6,4,4,8,6/
          KM1=KM+1
          NAZ(KM1)='M'
          J=1
          KRD=0
      DO 10 JJ=1,KR
          READ(5,*,end=11) MM(1,J),MM(3,J),(MM(K,J),K=4,3+KK(MM(1,J)))
     *	,(SIR(L,J),L=1,3)
          MM(2,J)=KK(MM(1,J))
	    IF(MM(1,J).GE.13)THEN
	    READ(5,*,end=11) (ANU(I,J),I=1,MM(2,J))
	                     ELSE
		ANU(1:MM(2,J),J)=1.0D0						  
	    ENDIF
                        DO K1=4,3+MM(2,J)
                 IF(MM(K1,J).EQ.-1.OR.MM(K1,J).EQ.0)GO TO 8
                     DO K2=1,KM
                            IF(LPORK(K2).EQ.MM(K1,J))GO TO 8
                     ENDDO
                 KRD=KRD+1
                 GO TO 10
  8              CONTINUE
                ENDDO
           J=J+1
 10   CONTINUE
          KR=KR-KRD
 11       CONTINUE
             DO  J=1,KR
			DO K=4,3+MM(2,J)
	             IF(MM(K,J).EQ.-1)THEN
				 MM(K,J)=KM1
				                   ELSE	
                   DO I=1,KM
                   II=LPORK(I)
                   IF(MM(K,J).EQ.II)THEN
				 MM(K,J)=I
	             GO TO 12
	             ENDIF
	             ENDDO
 12                CONTINUE
	             ENDIF
		    ENDDO
 		   ENDDO
            CALL PRINTR(KM1,1,KR,MM,ANU,SIR,NAZ,6)
C
C        TO  " Ci "
C
                     PK=1.0D0
                     DO  J=1,KR
                     NG=MM(1,J)
c                     SIR(3,J)=SIR(3,J)/1.987D0
                      SIR(3,J)=SIR(3,J)/8.3144D0
c                      IF(NG.LE.5) PK=1.D-12
c                      IF(NG.GT.5.AND.NG.LE.9 ) PK=1.D-6
c                      IF(NG.GE.10)             PK=1.D0
                      SIR(1,J)=SIR(1,J)*PK
                     ENDDO
          RETURN
          END
         SUBROUTINE PRINTR(KM1,NR,KR,MM,ANU,SIR,NAZ,NF)
         IMPLICIT REAL*8(A-H,O-Z)
         DIMENSION SIR(3,KR),MM(23,KR),ANU(20,KR)
         CHARACTER*16 NAZ(KM1)
         REAL*8 OB,NOB
         DATA OB/'<=>'/,NOB/' =>'/
c         
c        PRINT CHEMICAL REACTION FROM NR TO KR IN NF
c         
            DO 200 J=NR,KR
            I1=MM(4,J)
            I2=MM(5,J)
            I3=MM(6,J)
            I4=MM(7,J)
            I5=MM(8,J)
            I6=MM(9,J)
            ZR=OB
            IF(MM(3,J).EQ.1) ZR=NOB
            NG=MM(1,J)
            N= MM(2,J)
            GO TO (1,1,2,2,3,6,6,4,5,7,8,9,9,9,9,9,9,9),NG
 1    WRITE(NF,11) J,NAZ(I1),NAZ(I2),NAZ(I3),ZR,NAZ(I4),NAZ(I5),
     *             NAZ(I6),(SIR(K,J),K=1,3)
       GO TO 200
 2    WRITE(NF,21) J,NAZ(I1),NAZ(I2),NAZ(I3),ZR,NAZ(I4),NAZ(I5),
     *          (SIR(K,J),K=1,3)
       GO TO 200
 3    WRITE(NF,31) J,NAZ(I1),NAZ(I2),NAZ(I3),ZR,NAZ(I4),
     *          (SIR(K,J),K=1,3)
       GO TO 200
 4    WRITE(NF,41) J,NAZ(I1),NAZ(I2),        ZR,NAZ(I4),NAZ(I5),
     *          (SIR(K,J),K=1,3)
       GO TO 200
 5    WRITE(NF,51) J,NAZ(I1),NAZ(I2),        ZR,NAZ(I4),
     *          (SIR(K,J),K=1,3)
       GO TO 200
 6    WRITE(NF,61) J,NAZ(I1),NAZ(I2),ZR,NAZ(I4),NAZ(I5),NAZ(I6),
     *          (SIR(K,J),K=1,3)
       GO TO 200
 7    WRITE(NF,71) J,NAZ(I1),      ZR,NAZ(I4),NAZ(I5),NAZ(I6),
     *          (SIR(K,J),K=1,3)
       GO TO 200
 8    WRITE(NF,81) J,NAZ(I1),ZR,NAZ(I4),NAZ(I5),(SIR(K,J),K=1,3),N
	 GO TO 200
 9	CONTINUE
	WRITE(NF,91) J
 91   FORMAT(2X,I3\) 
	DO I=4,3+MM(2,J)
	IF(MM(I,J).NE.0)THEN
	WRITE(NF,92) ANU(I-3,J),NAZ(MM(I,J))
 92   FORMAT(1X,1PG10.3,'*',A4\)
	IF(I.NE.3+MM(2,J)/2.AND.I.NE.3+MM(2,J).AND.MM(I+1,J).NE.0)
     *WRITE(NF,93)
	ENDIF
	IF(I.EQ.3+MM(2,J)/2)WRITE(NF,94) ZR
	ENDDO
 93   FORMAT(1X,'+'\)
 94   FORMAT(1X,A4\)
	WRITE(NF,95) (SIR(K,J),K=1,3)
 95	FORMAT(2X,3(2X,1PG10.3,2X))
 11   FORMAT(2X,I3,1X,A4,'+ ',A4,'+ ',A4,A4,A4,'+ ',A4,'+ ',A4,
     *    2X,3(1PG10.3,2X))
 21   FORMAT(2X,I3,1X,A4,'+ ',A4,'+ ',A4,A4,A4,'+ ',A4,'  ',4X,
     *    2X,3(1PG10.3,2X))
 31   FORMAT(2X,I3,1X,A4,'+ ',A4,'+ ',A4,A4,A4,'  ',4X,'  ',4X,
     *    2X,3(1PG10.3,2X))
 41   FORMAT(2X,I3,1X,A4,'+ ',A4,'  ',4X,A4,A4,'+ ',A4,'  ',4X,
     *    2X,3(1PG10.3,2X))
 51   FORMAT(2X,I3,1X,A4,'+ ',A4,'  ',4X,A4,A4,'  ',4X,'  ',4X,
     *    2X,3(1PG10.3,2X))
 61   FORMAT(2X,I3,1X,A4,'+ ',A4,'  ',4X,A4,A4,'+ ',A4,'+ ',A4,
     *    2X,3(1PG10.3,2X))
 71   FORMAT(2X,I3,1X,A4,'  ',4X,'  ',4X,A4,A4,'+ ',A4,'+ ',A4,
     *    2X,3(1PG10.3,2X))
 81   FORMAT(2X,I3,1X,A4,'  ',4X,'  ',4X,A4,A4,'+ ',A4,'  ',4X,
     *    2X,3(1PG10.3,2X))
 200  CONTINUE
c      WRITE(NF,201)
c 201  FORMAT(1X,//)
      RETURN
      END
C=======================================================================
C=    Podprogramma dlja opredelenija temperatur[ T i davlenija R          =
C=    po zadann[m plotnosti RO , energii RO*E i sostave Y(i)           =
C=======================================================================
      SUBROUTINE PTAC_FUN(RO,ROE,Y,KM,P,T,A,CAP,VM,IER)
      IMPLICIT  REAL*8(A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
      COMMON    /HIT/HIT(6,1) /SMU/SMU(1)
      DIMENSION G(NMK),CH(NMK),CHT(NMK),Y(KM)
      E=ROE/RO
      IER=0
      IT=1
      ET=1.D-10
      VM=0.D0
      DO 11 I=1,KM
      G(I)=Y(I)
      VM=VM+G(I)
   11 CONTINUE
      VM=1.0D0/VM
      R0=8.3144D0/VM
      IF(T.LE.0)T=1.0D7/RO/R0
 10   CONTINUE
      TS=T
      CALL SJHALL(T,HIT,KM,CH)
      CALL SJHTAL(T,HIT,KM,CHT)
      H=0.D0
      HT=0.D0
      DO 1 I=1,KM
      H=H+CH(I)*G(I)
      HT=HT+CHT(I)*G(I)
    1 CONTINUE
      E1=H-R0*T
      ET1=HT-R0
      DT=(E1-E)/ET1
      T=T-DT
 2    IF(T.GT.0.0D0)GO TO 3
      T=(T+TS)/2
      GO TO 2
 3    CONTINUE
      IF(DABS(DT).LE.ET) GO TO 100
      IT=IT+1
      IF(IT.LE.100) GO TO 10
      IER=1
  100 CONTINUE
      P=RO*R0*T
      CAP=HT/(HT-R0)
      A=DSQRT(CAP*R0*T)
      IF(IER.EQ.0) GO TO 99
      PRINT 98,T,DT
   98 FORMAT(1X,5X,'_FUN - NET SHODIMOSTI  T=',1PE12.5,' DT=',E12.5)
   99 CONTINUE
      RETURN
      END
      
      
       SUBROUTINE PA_FUN(T,Y,N,CAP)
       IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
       DIMENSION G(NMK),H(NMK),Y(N)
       COMMON/HIT/HIT(6,1)/SMU/SMU(1)/PRTN/LIST
       SG=0.0D0
       DO 2 J=1,N
       G(J)=Y(J)
 2     SG=SG+G(J)
       NN=N
       CALL SJHTAL(T,HIT,NN,H)
       RG=8.3144D0*SG
       HT=0.0D0
       DO 3 J=1,N
       HT=HT+H(J)*G(J)
 3     CONTINUE
       CAP=HT/(HT-RG)
       RETURN
       END
       SUBROUTINE VZ_Z(T,Y,N,VZ)
       IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
       DIMENSION G(NMK),H(NMK),Y(N)
       COMMON/HIT/HIT(6,1)/SMU/SMU(1)/PRTN/LIST
       SG=0.0D0
       DO 2 J=1,N
       G(J)=Y(J)
 2     SG=SG+G(J)
       NN=N
       CALL SJHTAL(T,HIT,NN,H)
       RG=8.3144D0*SG
       HT=0.0D0
       DO 3 J=1,N
       HT=HT+H(J)*G(J)
 3     CONTINUE
       CAP=HT/(HT-RG)
       VZ=DSQRT(CAP*RG*T)
       RETURN
       END
       
       
       DOUBLE PRECISION FUNCTION VMOL(Y,KM)
       IMPLICIT REAL*8(A-H,O-Z)
       COMMON/SMU/SMU(1)
         DIMENSION Y(KM)
         S=0.D0
         DO 1 I=1,KM
 1       S=S+Y(I)
         VMOL=1.D0/S
         RETURN
         END
         
         
       SUBROUTINE ROE_FUN(P,RO,Y,N,ROE,T)
       IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
       DIMENSION G(NMK),H(NMK),Y(N)
       COMMON/HIT/HIT(6,1)/SMU/SMU(1)
       SG=0.0D0
       DO 2 J=1,N
       G(J)=Y(J)
 2     SG=SG+G(J)
       RG=8.3144D0*SG
       T=P/(RO*RG)
       NN=N
       CALL SJHALL(T,HIT,NN,H)
       E=-RG*T
       DO 3 J=1,N
       E=E+H(J)*G(J)
 3     CONTINUE
       ROE=RO*E 
       RETURN
       END
       SUBROUTINE PT_FUN(P,T,Y,N,RO,HH)
       IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
       DIMENSION G(NMK),H(NMK),Y(N)
       COMMON/HIT/HIT(6,1)/SMU/SMU(1)
       SG=0.0D0
       DO 2 J=1,N
       G(J)=Y(J)
 2     SG=SG+G(J)
       RG=8.3144D0*SG
       RO=P/(RO*RG*T)
       NN=N
       CALL SJHALL(T,HIT,NN,H)
       HH=0.0D0
       DO 3 J=1,N
       HH=HH+H(J)*G(J)
 3     CONTINUE
       RETURN
       END
       SUBROUTINE ENTROPIA(P,T,Y,N,SS)
       IMPLICIT REAL*8(A-H,O-Z)
      PARAMETER  (NMR=99,NMK=40,NMP=2,NMA=10)
       DIMENSION G(NMK),S(NMK),Y(N)
       COMMON/SMU/SMU(1)/SIS/SIS(6,1)
	P0=101325.D0
      RU=8.3144D0
       SG=0.0D0
       DO J=1,N
       G(J)=Y(J)
       SG=SG+G(J)
	 ENDDO
       NN=N
       CALL SJSALL(T,SIS,NN,S)
       SS=-RU*SG*DLOG(P/P0)
       DO  J=1,NN
	IF(G(J).GT.1.0D-30)THEN
	DSS=RU*DLOG(G(J)/SG)
	ELSE
	DSS=0.0D0
	ENDIF
       SS=SS+G(J)*(S(J)-DSS)
       ENDDO
       RETURN
       END
        Subroutine OpenO_GRG(IPR)
c        IMPLICIT REAL*8(A-H,O-Z)
       PARAMETER  (NMR=50,NMK=20,NMP=2,NMA=10)
       CHARACTER*16 ANAZ
       COMMON/NAZ/ANAZ(NMK)/NNN/KM
       Open(27,file='calc_struct.rez')
      IF(IPR.EQ.5)WRITE(27,*)'1 ','''Xsw'' ',''' Раст. ОТ УВ'' ','''M'''
       IF(IPR.LE.4)WRITE(27,*) '1 ','''time'' ',''' ВРЕМЯ'' ','''C'''
       WRITE(27,*) '2 ','''U'' ','''Скорость'' ','''M/C'''
       WRITE(27,*) '3 ','''P'' ',''' Давление '' ','''Па'''
       WRITE(27,*) '4 ','''T'' ','''Температура'' ','''K'''
       WRITE(27,*) '5 ','''R'' ',''' Плотность'' ','''КГ/M**3'''
       WRITE(27,*) '6 ','''V'' ',''' Уд. объем'' ','''M**3/КГ'''
       WRITE(27,*) '7 ','''A'' ','''Скорость звука'' ','''M/C'''
       WRITE(27,*) '8 ','''H1'' ','''Энтальпия'' ','''Дж/КГ'''
       WRITE(27,*) '9 ','''E'' ','''Вну. Энергия'' ','''Дж/КГ'''
       WRITE(27,*) '10 ','''S'' ','''Энтропия'' ','''Дж/КГ/K'''
       WRITE(27,*) '11 ','''MU'' ','''Молек. вес'' ','''КГ/Моль'''
       WRITE(27,*) '12 ','''CAPA'' ','''  '' ','''  '''
       WRITE(27,*) '13 ','''ID'' ',''' Номер точки '' ','''  '''
       WRITE(27,*) '14 ','''KEY'' ',''' Число шагов '' ','''  '''
       WRITE(27,*) '15 ','''KM'' ',''' Число компонентов '' ','''  '''
       DO I=1,KM
       WRITE(27,*)
     *  I+15,' ''',ANAZ(I),''' ','''Концентрация'' ','''Моль/КГ'''
       ENDDO
       Close(27)
       End
      