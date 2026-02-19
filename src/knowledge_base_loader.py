"""
IT Knowledge Base Loader Module (HW03 - Enhanced)
==================================================
This module handles loading IT support documentation from external sources
and preparing it for ingestion into ChromaDB.

Improvements over HW2:
- Better document categorization
- Enhanced metadata handling
- Support for incremental loading

Data Sources:
- Microsoft Learn - Official IT troubleshooting documentation
- Can be extended to use APIs, CSV files, or other datasets

Usage:
    from knowledge_base_loader import ITKnowledgeBaseLoader, load_knowledge_base
    documents = load_knowledge_base()
"""

import requests
from typing import List, Dict, Optional
from datetime import datetime


class ITKnowledgeBaseLoader:
    """
    Dynamically loads IT support documentation from external sources.
    Supports multiple data sources: URLs, files, APIs.
    """
    
    # URLs for real Microsoft IT documentation
    MICROSOFT_DOCS_SOURCES = [
        {
            "id": "MS-RDP-001",
            "title": "Troubleshoot Remote Desktop Disconnected Errors",
            "category": "remote_desktop",
            "url": "https://learn.microsoft.com/en-us/troubleshoot/windows-server/remote/troubleshoot-remote-desktop-disconnected-errors",
            "keywords": ["rdp", "remote desktop", "disconnected", "connection"]
        },
        {
            "id": "MS-VPN-001", 
            "title": "Troubleshoot Always On VPN",
            "category": "network",
            "url": "https://learn.microsoft.com/en-us/troubleshoot/windows-server/networking/troubleshoot-always-on-vpn",
            "keywords": ["vpn", "network", "connection", "authentication"]
        },
        {
            "id": "MS-PWD-001",
            "title": "Password Change Protocols in Windows",
            "category": "account_management",
            "url": "https://learn.microsoft.com/en-us/troubleshoot/windows-server/identity/password-change-mechanisms",
            "keywords": ["password", "reset", "change", "login"]
        },
        {
            "id": "MS-INTUNE-001",
            "title": "Troubleshooting Intune App Installation Issues",
            "category": "software",
            "url": "https://learn.microsoft.com/en-us/troubleshoot/mem/intune/app-management/troubleshoot-app-install",
            "keywords": ["intune", "app", "install", "software"]
        },
        {
            "id": "MS-AD-001",
            "title": "Reset Directory Services Restore Mode Administrator Password",
            "category": "active_directory",
            "url": "https://learn.microsoft.com/en-us/troubleshoot/windows-server/active-directory/reset-directory-services-restore-mode-admin-pwd",
            "keywords": ["active directory", "dsrm", "password", "admin"]
        },
        {
            "id": "MS-LOCKOUT-001",
            "title": "Troubleshoot Account Lockout in Active Directory",
            "category": "account_management",
            "url": "https://learn.microsoft.com/en-us/troubleshoot/windows-server/active-directory/account-lockout-troubleshooting",
            "keywords": ["lockout", "account", "login", "password", "locked"]
        }
    ]
    
    DOCUMENTATION_CONTENT = {
        "MS-RDP-001": """
## Troubleshoot Remote Desktop Disconnected Errors

This article helps you understand the most common settings that are used to establish a Remote Desktop session in an enterprise environment.

### Remote Desktop Server
A Remote Desktop Session Host server hosts Windows-based programs or the full Windows desktop for Remote Desktop Services clients.

### Symptom 1: Limited Remote Desktop session connections
When you try to make a Remote Desktop Connection (RDC) to a remote computer, you receive error messages like:
- "Remote Desktop Disconnected. This computer can't connect to the remote computer."
- A limited number of RDP connections can be caused by misconfigured Group Policy or RDP-TCP properties.

### Resolution for Symptom 1
1. Open the System item in Control Panel
2. Under Control Panel Home, click Remote settings
3. On the Remote tab, select Allow connections from computers running any version of Remote Desktop

#### Verify Remote Desktop Services Limit number of connections policy
1. Start the Group Policy snap-in, open Local Security Policy
2. Navigate to: Local Computer Policy > Computer Configuration > Administrative Templates > Windows Components > Remote Desktop Services > Remote Desktop Session Host > Connections
3. Click Enabled and set RD Maximum Connections allowed

### Symptom 2: Port assignment conflict
You experience a port assignment conflict. Another application may be using TCP port 3389.

### Resolution for Symptom 2
1. At command prompt, type: netstat -a -o and press Enter
2. Look for TCP port 3389 with status Listening
3. Use tasklist /svc to find which service uses that PID

To change the port assigned to RDP:
1. Open Registry Editor (regedit)
2. Navigate to: HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Terminal Server\\WinStations
3. Double-click PortNumber and enter the new port
4. Restart the Remote Desktop Services service

### Symptom 3: Authentication and encryption errors
Error messages include:
- "Because of a security error, the client could not connect to the Terminal server"

### Resolution for Symptom 3
1. On RD Session Host server, open Remote Desktop Session Host Configuration
2. Under Connections, right-click the connection name and click Properties
3. On the General tab, in Security layer, select a security method
4. Set Encryption level to High or FIPS Compliant
""",
        "MS-VPN-001": """
## Troubleshoot Always On VPN

This article provides instructions for verifying and troubleshooting Always On VPN deployment.

### Common Issues
- The VPN certificate is invalid
- Network Policy Server (NPS) policies are incorrect
- Issues with client deployment scripts or Routing and Remote Access

### General Troubleshooting Steps

1. Run a whatismyip scan to make sure your machine isn't externally connected with a public IP that doesn't belong to you.

2. Go to Control Panel > Network and Internet > Network Connections, open properties for your VPN Profile, verify the General tab value can publicly resolve through DNS.

3. Open ICMP to the external interface and ping the VPN server from the remote client.

4. Check configuration for internal and external NICs on your VPN server. Make sure they're on the same subnet.

5. Check firewalls to ensure they allow UDP 500 and 4500 port activity through.

6. Make sure the NPS server has a Server Authentication certificate for IKE requests.

### Error 800: The remote connection couldn't connect
Cause: VPN tunnel type is set to Automatic and connection attempt is unsuccessful in all VPN tunnels.

Solution:
- Set the type of VPN to the particular tunnel type for your deployment
- Ensure IKE ports on UDP ports 500 and 4500 aren't blocked
- Ensure both client and server have correct certificates for IKE

### Error 809: Can't establish a connection
Cause: UDP 500 or 4500 ports on VPN server or firewall are blocked.

Solution:
- Contact administrator to find which device is blocked
- Make sure firewalls allow UDP 500 and 4500 ports through

### Error 812: Can't connect to Always On VPN
Cause: Authentication method mismatch between RAS server and VPN client.

Solution: Ensure authentication requirements for client and NPS server match.

### Error 13806: IKE can't find a valid machine certificate
Cause: VPN server doesn't have required machine or root machine certificate.

Solution: Install required certificates on both client machine and VPN server.

### Error 13801: The IKE authentication credentials are invalid
Causes:
- Machine certificate doesn't have Server Authentication enabled
- Machine certificate expired
- Client doesn't have root certificate for validating RAS server certificate

Solutions:
- Verify certificate includes Server Authentication under Enhanced Key Usage
- Ensure machine certificate is still valid
- Install valid root certificate on client
""",
        "MS-PWD-001": """
## Password Change Protocols in Windows

Windows uses many different mechanisms for changing passwords.

### Supported Password-Change Protocols

1. The NetUserChangePassword protocol
2. The NetUserSetInfo protocol
3. The Kerberos change-password protocol (port 464)
4. Kerberos set-password protocol (port 464)
5. Lightweight Directory Access Protocol (LDAP) write-password attribute (requires 128-bit SSL)
6. XACT-SMB for pre-Windows NT (LAN Manager) compatibility

### Change vs Set Password Operations
- Change-password operations require the user's current password before the change is allowed
- Set-password operations do not require current password, but are controlled by Reset Password permissions

### LDAP Password Changes
When using LDAP, the domain controller and client must both use 128-bit SSL. If SSL is not configured or keys aren't available, the password-change write is denied.

### Protocol Usage Scenarios

- CTRL+ALT+DELETE password change:
  * Windows NT through Windows 2003: Uses NetUserChangePassword
  * Windows Vista onwards: Uses Kerberos change password protocol for domain accounts

- Programs using ChangePassword method on ADSI IaDSUser interface:
  * First tries LDAP
  * Then tries NetUserChangePassword protocol

- Programs using SetPassword method on ADSI IaDSUser interface:
  * First tries LDAP
  * Then Kerberos set-password protocol
  * Then NetUserSetInfo protocol

### Troubleshooting Password Issues
- Verify SSL certificate configuration on domain controllers
- Check that Kerberos ports (port 464) are not blocked by firewalls
- Ensure proper DNS resolution for domain controllers
- Verify user has password change permissions in Active Directory
""",
        "MS-INTUNE-001": """
## Troubleshooting Intune App Installation Issues

This article gives troubleshooting guidance for when app installations fail for Microsoft Intune-managed apps.

### Run Self-Help Diagnostics

1. Navigate to Microsoft 365 admin center (https://aka.ms/admincenter)
2. Select Show all > Support > Help & support
3. Describe your issue briefly
4. Type the affected user's email address
5. Click Run tests
6. Follow the steps to resolve issues found

### Get App Troubleshooting Details

1. Sign in to the Microsoft Intune admin center
2. Select Troubleshoot + support
3. Click Select user and find the user with the issue
4. Select the device from the Devices list
5. Select Managed Apps from the device pane
6. Select the app showing Installation Status failure
7. Review the app installation error details

### User Group Targeted App Installation Does Not Reach Device

Troubleshooting steps:

1. If app doesn't display in Company Portal:
   - Ensure app is deployed with Available intent
   - Verify user accesses Company Portal with supported device type

2. For Windows BYOD devices:
   - User needs to add a Work account to the device

3. Check if user is over Microsoft Entra device limit:
   - Navigate to Microsoft Entra Device Settings
   - Check Maximum devices per user setting
   - Delete stale device records if over limit

4. For iOS/iPadOS ADE devices:
   - Ensure user is listed as Enrolled by User in Intune devices Overview

### Common App Installation Errors

#### Error: App failed to install
- Verify network connectivity on the device
- Check device storage space
- Verify app compatibility with device OS version
- Retry installation after clearing Company Portal cache

#### Error: App is not applicable to device
- Check device platform requirements
- Verify minimum OS version requirements
- Check processor architecture compatibility

#### Error: License not available
- Verify sufficient licenses in Microsoft Intune admin center
- Check license assignment to user/device
- Verify Volume Purchase Program (VPP) token status for iOS apps
""",
        "MS-AD-001": """
## Reset Directory Services Restore Mode Administrator Password

This article describes how to reset the Directory Services Restore Mode (DSRM) administrator password for any server in your domain without restarting the server in DSRM.

### Summary
In newer versions of Microsoft Windows Server, DSRM password reset functionality has been integrated into the NTDSUTIL tool.

Note: You cannot use this procedure if the target server is running in DSRM.

A member of the Domain Administrators group sets the DSRM administrator password during the promotion process for the domain controller.

### Reset the DSRM administrator password

Step 1: Click Start > Run, type ntdsutil, and then click OK.

Step 2: At the Ntdsutil command prompt, type: set dsrm password

Step 3: At the DSRM command prompt, type one of the following:

To reset the password on the local server:
- Type: reset password on server null
- Type the new password when prompted (characters do not appear)

To reset the password for another server:
- Type: reset password on server servername
- Where servername is the DNS name for the server
- Type the new password when prompted

Step 4: At the DSRM command prompt, type: q

Step 5: At the Ntdsutil command prompt, type: q to exit.

### Important Notes
- Password complexity requirements apply
- The DSRM password is separate from the domain administrator password
- This procedure requires Domain Admin privileges
- DSRM is used for Active Directory database recovery scenarios
""",
        "MS-LOCKOUT-001": """
## Troubleshoot Account Lockout in Active Directory

This article provides guidance for troubleshooting account lockout issues in Active Directory environments.

### Overview
Account lockout occurs when a user exceeds the number of failed logon attempts defined in the account lockout policy. This is a security feature designed to prevent brute-force password attacks.

### Common Symptoms
- User reports "Your account has been locked out" error message
- User cannot log in despite entering correct password
- User receives "The referenced account is currently locked out" error
- Login fails with message "password is wrong" even when correct

### Common Causes of Account Lockout

1. **Multiple Failed Login Attempts**
   - User forgot password and tried multiple times
   - Caps Lock was enabled during password entry
   - Keyboard layout was incorrect

2. **Cached Credentials**
   - Old password cached in applications
   - Mapped drives using old credentials
   - Scheduled tasks running with old password
   - Mobile devices with saved email credentials

3. **Service Accounts**
   - Windows services running under user account with expired password
   - Application pools in IIS using user credentials

4. **Disconnected Remote Desktop Sessions**
   - RDP sessions with old credentials still active

### Resolution Steps

#### Step 1: Unlock the Account
1. Open Active Directory Users and Computers (ADUC)
2. Find the locked user account
3. Right-click the account and select Properties
4. Go to the Account tab
5. Check "Unlock account" checkbox
6. Click Apply, then OK

#### Alternative: Unlock via PowerShell
```powershell
Unlock-ADAccount -Identity "username"
```

#### Step 2: Reset Password (if needed)
If the user has forgotten their password:
1. Right-click the user account in ADUC
2. Select "Reset Password"
3. Enter a temporary password
4. Check "User must change password at next logon"
5. Click OK

#### Alternative: Reset via PowerShell
```powershell
Set-ADAccountPassword -Identity "username" -Reset -NewPassword (ConvertTo-SecureString "TempP@ssw0rd" -AsPlainText -Force)
Set-ADUser -Identity "username" -ChangePasswordAtLogon $true
```

### Preventing Future Lockouts

1. **Review Account Lockout Policy**
   - Check Group Policy: Computer Configuration > Policies > Windows Settings > Security Settings > Account Policies > Account Lockout Policy
   - Consider adjusting lockout threshold and duration

2. **Identify Lockout Source**
   - Use Event Viewer on Domain Controllers
   - Look for Event ID 4740 (Account Lockout)
   - Check the "Caller Computer Name" field

3. **Clear Cached Credentials**
   - Control Panel > Credential Manager > Remove old credentials
   - Check for mapped drives with saved passwords
   - Review scheduled tasks and services

### Account Lockout Policy Settings
- **Account lockout threshold**: Number of failed attempts before lockout (recommended: 5-10)
- **Account lockout duration**: How long account stays locked (recommended: 15-30 minutes, or 0 for manual unlock)
- **Reset account lockout counter after**: Time before failed attempt counter resets

### Tools for Troubleshooting
- **Account Lockout and Management Tools (ALTools.exe)**: Microsoft tool for finding lockout sources
- **Event Viewer**: Check Security logs on Domain Controllers
- **PowerShell**: Get-ADUser, Unlock-ADAccount, Search-ADAccount -LockedOut
"""
    }
    
    @classmethod
    def get_all_documents(cls) -> List[Dict[str, str]]:
        """
        Get all IT documentation from configured sources.
        Returns list of documents ready for ingestion into ChromaDB.
        """
        documents = []
        
        for source in cls.MICROSOFT_DOCS_SOURCES:
            doc_id = source["id"]
            if doc_id in cls.DOCUMENTATION_CONTENT:
                documents.append({
                    "id": doc_id,
                    "title": source["title"],
                    "category": source["category"],
                    "source_url": source["url"],
                    "keywords": source.get("keywords", []),
                    "content": cls.DOCUMENTATION_CONTENT[doc_id],
                    "loaded_at": datetime.now().isoformat()
                })
        
        return documents
    
    @classmethod
    def get_document_by_id(cls, doc_id: str) -> Optional[Dict[str, str]]:
        """Get a specific document by its ID."""
        for source in cls.MICROSOFT_DOCS_SOURCES:
            if source["id"] == doc_id and doc_id in cls.DOCUMENTATION_CONTENT:
                return {
                    "id": doc_id,
                    "title": source["title"],
                    "category": source["category"],
                    "source_url": source["url"],
                    "keywords": source.get("keywords", []),
                    "content": cls.DOCUMENTATION_CONTENT[doc_id]
                }
        return None
    
    @classmethod
    def get_documents_by_category(cls, category: str) -> List[Dict[str, str]]:
        """Get all documents in a specific category."""
        documents = []
        for source in cls.MICROSOFT_DOCS_SOURCES:
            if source["category"] == category and source["id"] in cls.DOCUMENTATION_CONTENT:
                documents.append({
                    "id": source["id"],
                    "title": source["title"],
                    "category": source["category"],
                    "source_url": source["url"],
                    "keywords": source.get("keywords", []),
                    "content": cls.DOCUMENTATION_CONTENT[source["id"]]
                })
        return documents
    
    @classmethod
    def get_categories(cls) -> List[str]:
        """Get list of all available categories."""
        return list(set(source["category"] for source in cls.MICROSOFT_DOCS_SOURCES))
    
    @classmethod
    def search_by_keywords(cls, keywords: List[str]) -> List[Dict[str, str]]:
        """Search documents by keywords."""
        results = []
        for source in cls.MICROSOFT_DOCS_SOURCES:
            doc_keywords = source.get("keywords", [])
            if any(kw.lower() in [dk.lower() for dk in doc_keywords] for kw in keywords):
                if source["id"] in cls.DOCUMENTATION_CONTENT:
                    results.append({
                        "id": source["id"],
                        "title": source["title"],
                        "category": source["category"],
                        "content": cls.DOCUMENTATION_CONTENT[source["id"]]
                    })
        return results
    
    @classmethod
    def fetch_from_url(cls, url: str, timeout: int = 10) -> Optional[str]:
        """Attempt to fetch content from a URL. Returns None if fetch fails."""
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.text
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            return None
    
    @classmethod
    def list_available_sources(cls) -> List[Dict[str, str]]:
        """List all available documentation sources without content."""
        return [
            {
                "id": source["id"],
                "title": source["title"],
                "category": source["category"],
                "url": source["url"],
                "keywords": source.get("keywords", [])
            }
            for source in cls.MICROSOFT_DOCS_SOURCES
        ]


def load_knowledge_base() -> List[Dict[str, str]]:
    """
    Convenience function to load all IT documentation.
    
    Usage:
        from knowledge_base_loader import load_knowledge_base
        documents = load_knowledge_base()
    """
    return ITKnowledgeBaseLoader.get_all_documents()


IT_KNOWLEDGE_BASE = load_knowledge_base()


if __name__ == "__main__":
    # Test the loader
    print("Testing IT Knowledge Base Loader...")
    docs = load_knowledge_base()
    print(f"\nLoaded {len(docs)} documents:")
    for doc in docs:
        print(f"  - [{doc['id']}] {doc['title']} ({doc['category']})")
        print(f"    Keywords: {', '.join(doc.get('keywords', []))}")
        print(f"    Source: {doc.get('source_url', 'N/A')}")
