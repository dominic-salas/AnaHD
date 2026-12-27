; Inno Setup 6 script: turns the standalone build (dist\AnaHD, from
; scripts/build_windows.py) into one installer:
;   iscc /DAppVersion=0.1.0 packaging\installer.iss
; (add /O<folder> to put the setup somewhere other than dist\).
; Installs per user by default (no admin rights needed), or for all users.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{3C9E4A71-8B2D-4F6A-9E15-7D0B2A6C4E83}
AppName=AnaHD
AppVersion={#AppVersion}
AppPublisher=Dominic Salas
DefaultDirName={autopf}\AnaHD
DefaultGroupName=AnaHD
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=AnaHD-{#AppVersion}-setup
SetupIconFile=..\build\windows\anahd.ico
UninstallDisplayIcon={app}\AnaHD.exe
UninstallDisplayName=AnaHD
; The logo in the setup's own pages, one picture per screen scaling (100, 150 and 200%).
WizardSmallImageFile=..\build\windows\wizard-small-100.bmp,..\build\windows\wizard-small-150.bmp,..\build\windows\wizard-small-200.bmp
WizardImageFile=..\build\windows\wizard-large-100.bmp,..\build\windows\wizard-large-150.bmp,..\build\windows\wizard-large-200.bmp
VersionInfoVersion={#AppVersion}
VersionInfoCompany=Dominic Salas
VersionInfoDescription=AnaHD Setup
VersionInfoProductName=AnaHD
; PyTorch's CUDA libraries are most of the size. Strongest settings: a GitHub release
; file must stay under 2 GiB (the folder is ~5 GB).
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=8
DiskSpanning=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
; Setup ends by telling Windows to read its icons again (see CurStepChanged below as well).
ChangesAssociations=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut (drop recordings on it)"; GroupDescription: "Shortcuts:"

; An update replaces the program's own libraries instead of adding to them: versions differ
; in which files they have, and the ones no longer used would stay behind (50 MB and more).
[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\AnaHD\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\AnaHD"; Filename: "{app}\AnaHD.exe"; Comment: "Clean HD video from analog FPV recordings"
Name: "{group}\Uninstall AnaHD"; Filename: "{uninstallexe}"
Name: "{autodesktop}\AnaHD"; Filename: "{app}\AnaHD.exe"; Comment: "Clean HD video from analog FPV recordings"; Tasks: desktopicon

[Run]
Filename: "{app}\AnaHD.exe"; Description: "Start AnaHD"; Flags: nowait postinstall skipifsilent

[Code]
// After an update Windows went on showing the icon it remembered from the old AnaHD.exe, on
// the taskbar too ("ie4uinit -show" did not change that). So setup says which files changed.
const
  SHCNE_UPDATEITEM = $2000;
  SHCNF_PATHW_FLUSH = $1005;

procedure SHChangeNotify(Event: Integer; Flags: Cardinal; Item1: String; Item2: Cardinal);
  external 'SHChangeNotify@shell32.dll stdcall setuponly';

procedure TellWindowsItChanged(Path: String);
begin
  Path := ExpandConstant(Path);
  if FileExists(Path) then
    SHChangeNotify(SHCNE_UPDATEITEM, SHCNF_PATHW_FLUSH, Path, 0);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    TellWindowsItChanged('{app}\AnaHD.exe');
    TellWindowsItChanged('{group}\AnaHD.lnk');
    TellWindowsItChanged('{autodesktop}\AnaHD.lnk');
    TellWindowsItChanged('{userappdata}\Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar\AnaHD.lnk');
  end;
end;

// AnaHD keeps its model cache in the user's local app-data folder. Offer to remove it;
// never touch anything else (recordings and cleaned clips stay where they are).
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Data := ExpandConstant('{localappdata}\AnaHD');
    if DirExists(Data) and (not UninstallSilent) then
      if MsgBox('Also remove AnaHD''s model cache and TensorRT download (' + Data + ')? ' +
                'Your videos are not affected.', mbConfirmation, MB_YESNO) = IDYES then
        DelTree(Data, True, True, True);
  end;
end;
