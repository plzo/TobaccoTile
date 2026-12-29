; Shared installer: MODE is installed or portable.
Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"
Name "CropTobacco ${VERSION}"
OutFile "${OUTPUT}"
InstallDir "D:\yang.xie\software\CropTobacco"
RequestExecutionLevel user
SetCompressor /SOLID lzma
!define MUI_ICON "${ICON}"
!define MUI_UNICON "${ICON}"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "CropTobacco ${VERSION}"
!if "${MODE}" == "portable"
!define MUI_WELCOMEPAGE_TEXT "将便携程序部署到所选目录，或更新之前部署的版本。不会创建快捷方式或卸载项。升级前请关闭软件。"
!else
!define MUI_WELCOMEPAGE_TEXT "安装图像裁剪与标注工具。无需预装 Python。再次运行安装程序可在原目录升级。升级前请关闭软件。"
!endif
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\CropTobacco.exe"
!insertmacro MUI_PAGE_FINISH
!if "${MODE}" == "installed"
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!endif
!insertmacro MUI_LANGUAGE "SimpChinese"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "本程序需要 64 位 Windows。"
    Abort
  ${EndIf}
  SetRegView 64
!if "${MODE}" == "portable"
  ClearErrors
  FileOpen $0 "$LOCALAPPDATA\CropTobacco\portable-location.txt" r
  IfErrors portable_done
  FileRead $0 $1
  FileClose $0
  ${If} $1 != ""
    StrCpy $INSTDIR $1
  ${EndIf}
  portable_done:
!else
  ReadRegStr $0 HKCU "Software\CropTobacco" "InstallLocation"
  ${If} $0 != ""
    StrCpy $INSTDIR $0
  ${EndIf}
!endif
FunctionEnd

Section "CropTobacco" SEC_MAIN
  FindWindow $0 "" "CropTobacco 图像裁剪工具"
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "请先关闭 CropTobacco，再重新运行安装程序。"
    Abort
  ${EndIf}
  SetOutPath "$INSTDIR"
  SetOverwrite on
  ClearErrors
  File /r "${PAYLOAD}\*.*"
  ${If} ${Errors}
    MessageBox MB_ICONSTOP "文件写入失败。请确认软件已关闭，目录可写，且磁盘空间充足。"
    Abort
  ${EndIf}
!if "${MODE}" == "portable"
  CreateDirectory "$LOCALAPPDATA\CropTobacco"
  FileOpen $0 "$LOCALAPPDATA\CropTobacco\portable-location.txt" w
  FileWrite $0 "$INSTDIR"
  FileClose $0
!else
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateDirectory "$SMPROGRAMS\CropTobacco"
  CreateShortcut "$SMPROGRAMS\CropTobacco\CropTobacco.lnk" "$INSTDIR\CropTobacco.exe"
  CreateShortcut "$DESKTOP\CropTobacco.lnk" "$INSTDIR\CropTobacco.exe"
  WriteRegStr HKCU "Software\CropTobacco" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco" "DisplayName" "CropTobacco 图像裁剪工具"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco" "DisplayIcon" "$INSTDIR\CropTobacco.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco" "UninstallString" '$\"$INSTDIR\Uninstall.exe$\"'
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco" "NoRepair" 1
!endif
SectionEnd

!if "${MODE}" == "installed"
Section "Uninstall"
  SetRegView 64
  FindWindow $0 "" "CropTobacco 图像裁剪工具"
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "请先关闭 CropTobacco 再卸载。"
    Abort
  ${EndIf}
  Delete "$INSTDIR\CropTobacco.exe"
  Delete "$INSTDIR\使用说明.md"
  Delete "$INSTDIR\发布说明.md"
  RMDir /r "$INSTDIR\_internal"
  Delete "$DESKTOP\CropTobacco.lnk"
  Delete "$SMPROGRAMS\CropTobacco\CropTobacco.lnk"
  RMDir "$SMPROGRAMS\CropTobacco"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\CropTobacco"
  DeleteRegKey HKCU "Software\CropTobacco"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
!endif
